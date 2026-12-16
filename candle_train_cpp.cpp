#include <iostream>
#include <fstream>
#include <filesystem>
#include <vector>
#include <cstdint>
#include <string>
#include <cmath>
#include <cstddef>
#include <random>
#include <numeric>
#include <ctime>
#include <chrono>

class BaseModel {
public:
    virtual ~BaseModel() = default;

    // Прямой проход
    virtual void forward(const std::vector<float>& input, std::vector<float>& output) = 0;

    // Количество параметров (веса + bias)
    virtual size_t getParameterCount() const = 0;

    // Получить все параметры в один плоский вектор (для GA)
    virtual std::vector<float> getParameters() const = 0;

    // Установить параметры из плоского вектора (для GA)
    virtual void setParameters(const std::vector<float>& params) = 0;

    // GELU (точная формула через функцию ошибок erf)
    static float gelu(float x) noexcept {
        constexpr float inv_sqrt2 = 0.7071067811865475f; // 1 / √2
        return 0.5f * x * (1.0f + std::erff(x * inv_sqrt2));
    }

    static float sigmoid(float x) noexcept {
        return 1.0f / (1.0f + std::exp(-x));
    }

    // Сериализация в массив байтов / загрузка из него
    virtual std::vector<uint8_t> toBytes() const = 0;
    virtual bool fromBytes(const std::vector<uint8_t>& data) = 0;

    // Запись в файл
    bool saveToFile(const std::string& path) const {
        const std::vector<uint8_t> bytes = toBytes();
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
        return f.good();
    }

    // Чтение из файла
    bool loadFromFile(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        const std::streamsize size = f.tellg();
        if (size < 0) return false;
        f.seekg(0, std::ios::beg);
        std::vector<uint8_t> bytes(static_cast<size_t>(size));
        if (size > 0 && !f.read(reinterpret_cast<char*>(bytes.data()), size))
            return false;
        return fromBytes(bytes);
    }
    // ==================== Матричные helpers (оптимизированные) ====================
protected:
    // weights хранятся в формате (out × in) row-major
    // W[j * in + i] — коэффициент для выхода j, входа i
    static void matvec(const float* W, const float* x, float* y, size_t in, size_t out) noexcept {
        for (size_t j = 0; j < out; ++j) {
            float sum = 0.0f;
            const float* row = W + j * in; // consecutive memory!
            for (size_t i = 0; i < in; ++i)
                sum += row[i] * x[i];
            y[j] = sum;
        }
    }

    static void add_bias(float* x, const float* b, size_t n) noexcept {
        for (size_t i = 0; i < n; ++i)
            x[i] += b[i];
    }

    static void apply_gelu(float* x, size_t n) noexcept {
        for (size_t i = 0; i < n; ++i)
            x[i] = gelu(x[i]);
    }
    static void linear_gelu(
        const float* W,
        const float* x,
        const float* b,
        float* y,
        size_t in,
        size_t out,
        bool use_gelu
    ) noexcept
    {
        for (size_t j = 0; j < out; ++j) {

            const float* row = W + j * in;

            float sum = b[j];

            for (size_t i = 0; i < in; ++i) {
                sum += row[i] * x[i];
            }

            if (use_gelu) {
                sum = gelu(sum);
            }

            y[j] = sum;
        }
    }
};

// Модель из candle_train.py: 6 входов -> ReLU-слои -> 1 логит -> сигмоида.
// Формат файла: int32 число слоёв; для каждого слоя int32 out, int32 in,
// затем float32 W (out*in, построчно) и float32 b (out).
class CandleNet : public BaseModel {
private:
    static constexpr size_t N_IN = 6;   // o, c, e, x, d, |x-e|, открытие, закрытие, цена входа, цена выхода (тейка), модуль разности вход тейк

    std::vector<size_t> sizes;                  // {6, h1, ..., 1}
    std::vector<std::vector<float>> weights;    // (out × in), row-major
    std::vector<std::vector<float>> biases;
    std::vector<float> buf1, buf2;              // буферы без аллокаций на инференсе

    // логит по готовому массиву из 6 признаков
    float logit(const float* in) noexcept {
        const float* a = in;
        const size_t L = sizes.size() - 1;
        for (size_t l = 0; l < L; ++l) {
            const size_t n_in = sizes[l], n_out = sizes[l + 1];
            float* z = (l % 2 == 0) ? buf1.data() : buf2.data();
            const float* W = weights[l].data();
            const float* b = biases[l].data();
            const bool hidden = (l + 1 < L);
            for (size_t j = 0; j < n_out; ++j) {
                const float* row = W + j * n_in;
                float s = b[j];
                for (size_t i = 0; i < n_in; ++i) s += row[i] * a[i];
                z[j] = hidden ? std::max(0.0f, s) : s;   // ReLU / линейный выход
            }
            a = z;
        }
        return a[0];
    }

public:
    CandleNet() = default;

    bool isLoaded() const { return !sizes.empty(); }

    // Быстрый путь: |x-e| считается внутри, как в Python. Без аллокаций.
    // d: 0 - лонг, 1 - шорт. Не потокобезопасно (общие буферы).
    float predict(float o, float c, float e, float x, float d) noexcept {
        const float in[N_IN] = { o, c, e, x, d, std::fabs(x - e) };
        return sigmoid(logit(in));
    }

    // Интерфейс BaseModel: input = 6 готовых признаков, output[0] = вероятность
    void forward(const std::vector<float>& input, std::vector<float>& output) override {
        if (output.size() != 1) output.resize(1);
        output[0] = sigmoid(logit(input.data()));
    }

    size_t getParameterCount() const override {
        size_t cnt = 0;
        for (size_t l = 0; l + 1 < sizes.size(); ++l)
            cnt += sizes[l] * sizes[l + 1] + sizes[l + 1];
        return cnt;
    }

    std::vector<float> getParameters() const override {
        std::vector<float> p;
        p.reserve(getParameterCount());
        for (const auto& w : weights) p.insert(p.end(), w.begin(), w.end());
        for (const auto& b : biases)  p.insert(p.end(), b.begin(), b.end());
        return p;
    }

    void setParameters(const std::vector<float>& p) override {
        if (p.size() != getParameterCount()) return;
        size_t idx = 0;
        for (auto& w : weights) { std::copy_n(p.data() + idx, w.size(), w.begin()); idx += w.size(); }
        for (auto& b : biases) { std::copy_n(p.data() + idx, b.size(), b.begin()); idx += b.size(); }
    }

    std::vector<uint8_t> toBytes() const override {
        std::vector<uint8_t> out;
        auto put = [&out](const void* p, size_t n) {
            const uint8_t* b = static_cast<const uint8_t*>(p);
            out.insert(out.end(), b, b + n);
            };
        const int32_t L = static_cast<int32_t>(sizes.size()) - 1;
        put(&L, 4);
        for (int32_t l = 0; l < L; ++l) {
            const int32_t n_out = static_cast<int32_t>(sizes[l + 1]);
            const int32_t n_in = static_cast<int32_t>(sizes[l]);
            put(&n_out, 4);
            put(&n_in, 4);
            put(weights[l].data(), weights[l].size() * 4);
            put(biases[l].data(), biases[l].size() * 4);
        }
        return out;
    }

    bool fromBytes(const std::vector<uint8_t>& data) override {
        size_t pos = 0;
        auto get = [&](void* dst, size_t n) -> bool {
            if (data.size() - pos < n) return false;
            std::memcpy(dst, data.data() + pos, n);
            pos += n;
            return true;
            };

        int32_t L = 0;
        if (!get(&L, 4) || L < 1 || L > 64) return false;

        std::vector<size_t> new_sizes;
        std::vector<std::vector<float>> new_w(L), new_b(L);
        for (int32_t l = 0; l < L; ++l) {
            int32_t n_out = 0, n_in = 0;
            if (!get(&n_out, 4) || !get(&n_in, 4) || n_out <= 0 || n_in <= 0) return false;
            if (l == 0) {
                if (static_cast<size_t>(n_in) != N_IN) return false;
                new_sizes.push_back(n_in);
            }
            else if (static_cast<size_t>(n_in) != new_sizes.back()) {
                return false;                       // слои не стыкуются
            }
            new_sizes.push_back(n_out);
            new_w[l].resize(static_cast<size_t>(n_out) * n_in);
            new_b[l].resize(n_out);
            if (!get(new_w[l].data(), new_w[l].size() * 4)) return false;
            if (!get(new_b[l].data(), new_b[l].size() * 4)) return false;
        }
        if (new_sizes.back() != 1 || pos != data.size()) return false;

        sizes = std::move(new_sizes);
        weights = std::move(new_w);
        biases = std::move(new_b);
        const size_t mx = *std::max_element(sizes.begin(), sizes.end());
        buf1.assign(mx, 0.0f);
        buf2.assign(mx, 0.0f);
        return true;
    }
};

void bench(const std::string& path) {
    CandleNet net;
    if (!net.loadFromFile(path)) { std::cout << path << ": ошибка загрузки\n"; return; }

    constexpr size_t N = 1 << 16;          // 65536 разных входов (влезают в кэш)
    constexpr int REPEATS = 200;           // прогонов по массиву
    std::mt19937 gen(1);
    std::uniform_real_distribution<float> u(0.001f, 0.999f);

    std::vector<float> o(N), c(N), e(N), x(N), d(N);
    for (size_t i = 0; i < N; ++i) {
        o[i] = u(gen); c[i] = u(gen); e[i] = u(gen); x[i] = u(gen);
        d[i] = (i & 1) ? 1.0f : 0.0f;
    }

    float sink = 0.0f;
    for (size_t i = 0; i < N; ++i) sink += net.predict(o[i], c[i], e[i], x[i], d[i]);   // прогрев

    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPEATS; ++r)
        for (size_t i = 0; i < N; ++i)
            sink += net.predict(o[i], c[i], e[i], x[i], d[i]);
    auto t1 = std::chrono::steady_clock::now();

    const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    const double calls = double(N) * REPEATS;
    std::cout << path << ": " << ns / calls << " ns on predict, "
        << calls / ns * 1e3 << " millions calls/s (sink=" << sink << ")\n";
}

int main()
{
    CandleNet net;
    if (!net.loadFromFile("mlp_6-16-8-1.bin")) { /* ошибка */ }
    float p1 = net.predict(0.50f, 0.50f, 0.05f, 0.95f, 0.0f);   // вероятность выхода
    float p2 = net.predict(0.10f, 0.90f, 0.70f, 0.05f, 1.0f);   // вероятность выхода
    float p3 = net.predict(0.10f, 0.10f, 0.99f, 0.01f, 1.0f);   // вероятность выхода
    float p4 = net.predict(0.90f, 0.90f, 0.01f, 0.99f, 0.0f);   // вероятность выхода
    float p5 = net.predict(0.10f, 0.10f, 0.01f, 0.99f, 0.0f);   // вероятность выхода
    std::cout << p1 << " " << p2 << " " << p3 << " " << p4 << " " << p5 << std::endl;
    bench("mlp_6-16-8-1.bin");
}