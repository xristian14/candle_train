import os
import time
import zipfile
import requests

# --- НАСТРОЙКИ ---
SYMBOL = "BTCUSDT"
START_YEAR, START_MONTH = 2020, 1
END_YEAR, END_MONTH = 2026, 12
DATA_DIR = rf"E:\BinanceData\{SYMBOL}_aggTrades"
MAX_RETRIES = 5          # подряд неудачных попыток БЕЗ прогресса
FAILED_MONTHS = []

os.makedirs(DATA_DIR, exist_ok=True)


def generate_months(start_y, start_m, end_y, end_m):
    y, m = start_y, start_m
    while (y, m) <= (end_y, end_m):
        yield f"{y}-{m:02d}"
        m += 1
        if m > 12:
            m = 1
            y += 1


class NotFound(Exception):
    pass


def zip_is_valid(path: str, full_check: bool = False) -> bool:
    """Быстрая проверка: у обрезанного файла zip не откроется."""
    try:
        with zipfile.ZipFile(path) as zf:
            if full_check:
                return zf.testzip() is None
            return len(zf.namelist()) > 0
    except (zipfile.BadZipFile, OSError):
        return False


def download_zip(url: str, zip_path: str) -> None:
    """Скачивает с докачкой (Range). Итоговый файл появляется только
    после полной проверки, до этого данные лежат в .part."""
    part_path = zip_path + ".part"
    fails = 0

    while fails < MAX_RETRIES:
        pos = os.path.getsize(part_path) if os.path.exists(part_path) else 0
        headers = {"Range": f"bytes={pos}-"} if pos else {}
        try:
            with requests.get(url, headers=headers, stream=True,
                              timeout=(15, 60)) as resp:
                if resp.status_code == 404:
                    raise NotFound()
                if resp.status_code == 416:
                    pass  # .part уже полный, проверим ниже
                else:
                    resp.raise_for_status()
                    if pos and resp.status_code != 206:
                        pos = 0  # сервер проигнорировал Range
                    with open(part_path, "ab" if pos else "wb") as f:
                        for chunk in resp.iter_content(chunk_size=256 * 1024):
                            f.write(chunk)

            if not zip_is_valid(part_path, full_check=True):
                os.remove(part_path)
                fails += 1
                print("\n   архив битый, качаю заново...", end=" ", flush=True)
                continue

            os.replace(part_path, zip_path)
            return

        except NotFound:
            raise
        except (requests.exceptions.RequestException, OSError) as e:
            new_pos = os.path.getsize(part_path) if os.path.exists(part_path) else 0
            if new_pos > pos:
                fails = 0  # прогресс есть
            else:
                fails += 1
            print(f"\n   {type(e).__name__} на {new_pos / 1024 / 1024:.0f} МБ, "
                  f"докачиваю ({fails}/{MAX_RETRIES})...", end=" ", flush=True)
            time.sleep(3)

    raise RuntimeError(f"Не удалось скачать {url}")


def fetch_month(ym: str) -> None:
    file_name = f"{SYMBOL}-aggTrades-{ym}.zip"
    zip_path = os.path.join(DATA_DIR, file_name)

    host = "data" + "." + "binance" + "." + "vision"
    url = f"https://{host}/data/futures/um/monthly/aggTrades/{SYMBOL}/{file_name}"

    print(f"[{ym}] ", end="", flush=True)

    if os.path.exists(zip_path):
        if zip_is_valid(zip_path):
            size = os.path.getsize(zip_path) / 1024 / 1024
            print(f"уже есть ({size:.0f} МБ).")
            return
        print("файл повреждён, качаю заново... ", end="", flush=True)
        os.remove(zip_path)

    print("Скачивание...", end=" ", flush=True)
    try:
        download_zip(url, zip_path)
    except NotFound:
        print("Пропуск (архива нет на сервере, HTTP 404).")
        return
    except RuntimeError:
        print("\n   ПРОПУСК (не удалось скачать).")
        FAILED_MONTHS.append(ym)
        return

    size = os.path.getsize(zip_path) / 1024 / 1024
    print(f"Готово ({size:.0f} МБ).")


if __name__ == "__main__":
    for ym in generate_months(START_YEAR, START_MONTH, END_YEAR, END_MONTH):
        fetch_month(ym)

    print(f"\nДанные в: {DATA_DIR}")
    if FAILED_MONTHS:
        print(f"Не скачались: {', '.join(FAILED_MONTHS)}")
        print("Запустите скрипт ещё раз: готовые файлы пропустятся, "
              "остальные докачаются.")
    else:
        print("Все доступные месяцы скачаны.")