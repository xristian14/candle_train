I discovered a problem with determining whether a take-profit order was executed in a backtest when using only OHLCV candlesticks. Specifically, if a position was entered on a single candlestick and the take-profit level is also within that candlestick’s range, the question is: did the take-profit trigger?

Some online sources suggested determining the price direction within the candlestick—whether it started at the high or low—based on the proximity of the high and low to the open and close, and then checking whether the take-profit would have triggered after entry in that order. They also recommended adding noise to ensure a close take-profit is executed even if the price is already moving in the opposite direction of the take-profit target.

I decided to conduct a statistical test using examples and train an MLP neural network to output the probability that, given the OHLC data as well as the entry price and take-profit price, the position would be exited. I downloaded archives from Binance containing nearly 7 years of aggregated transaction data for the BTC/USDT futures contract. I generated 3-minute candlesticks to check whether the take-profit was triggered on that candlestick. I used 20 random examples of entry and exit prices for long positions and 20 for short positions for each candlestick. I then checked whether the take-profit was triggered after entry.

This resulted in a dataset consisting of 42,000,000 training examples and an additional 6,000,000 validation examples. There were a total of 1,200,000 candlesticks.

The inputs are: o, c, e, x, |x-e|, d.

o (open-low)/(high-low) (where the candle’s open was relative to the candle’s range)

c (close-low)/(high-low) (where the candle’s close was relative to the candle’s range)

e (entry-low)/(high-low) (where the entry point was relative to the candle’s range)

x (exit-low)/(high-low) (where the exit point was relative to the candle’s range)

|x-e| (the absolute value of the difference between the entry and exit points, to simplify the MLP task)

d (direction, 0 long, 1 short)

Output: probability of exit 1 or 0.



I only tested exits using limit orders, meaning the exit price is better than the entry price—that is, the exit price is guaranteed to be no lower than the entry price for a long position and no higher than the entry price for a short position.



This model can then be used in a backtest to determine the probability of a take-profit order triggering on the same candle as the entry (i.e., using a probability-based random number generator to determine whether an exit occurred).

Here are the results, showing examples across different MLP architectures, their inputs, and the probability of the take-profit triggering:

### 3 trained MLPs (6-8-1, 6-8-4-1, 6-16-8-1)
### Prediction Examples (Exit Probability)

| scenario | o | c | e | x | d | 6-8-1 | 6-8-4-1 | 6-16-8-1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| bullish, long, exit near entry | 0.10 | 0.90 | 0.40 | 0.45 | 0 | 1.000 | 1.000 | 1.000 |
| bullish, long, TP near high | 0.10 | 0.90 | 0.30 | 0.95 | 0 | 1.000 | 0.998 | 1.000 |
| bearish, long, TP near high | 0.90 | 0.10 | 0.30 | 0.95 | 0 | 0.036 | 0.058 | 0.044 |
| bullish, short, TP near low | 0.10 | 0.90 | 0.70 | 0.05 | 1 | 0.035 | 0.057 | 0.041 |
| bearish, short, TP near low | 0.90 | 0.10 | 0.70 | 0.05 | 1 | 1.000 | 0.999 | 1.000 |
| bearish, short, exit near entry | 0.90 | 0.10 | 0.50 | 0.45 | 1 | 1.000 | 1.000 | 1.000 |
| doji, entry 0.5, exit 0.8, long | 0.50 | 0.50 | 0.50 | 0.80 | 0 | 0.956 | 0.976 | 0.941 |
| doji, entry 0.5, exit 0.2, short | 0.50 | 0.50 | 0.50 | 0.20 | 1 | 0.957 | 0.967 | 0.956 |
| long: entry near low, exit near high | 0.50 | 0.50 | 0.05 | 0.95 | 0 | 0.363 | 0.368 | 0.544 |
| short: entry near high, exit near low | 0.50 | 0.50 | 0.95 | 0.05 | 1 | 0.367 | 0.384 | 0.542 |
| long: exit almost equal to entry | 0.30 | 0.70 | 0.50 | 0.51 | 0 | 1.000 | 1.000 | 1.000 |

### Example input

**Candle:**

| Open | High | Low | Close |
| :---: | :---: | :---: | :---: |
| $92 | $110 | $90 | $108 |

**Trade:**

| Entry | TP | Dir |
| :---: | :---: | :---: |
| $96 | $109 | Long |

**MLP input vector:** `[0.10, 0.90, 0.30, 0.95, 0.65, 0]`




**Files**

• CandleHighLow.py — Downloads historical data from Binance (saves to E:\).

• candle_train.py — Trains MLP models and exports weights to .bin.

• candle_train_cpp.cpp — C++ inference test and latency benchmark.

• mlp_6-8-1.bin, mlp_6-8-4-1.bin, mlp_6-16-8-1.bin — Exported models.

• log_20261216_145550.txt — Training log.



C++ Test:

0.544397 0.0412948 0.540247 0.554639 0.466284

mlp_6-16-8-1.bin: 160.957 ns on predict, 6.21282 millions calls/s (sink=1.102e+07)
