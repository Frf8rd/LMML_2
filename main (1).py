"""Walu Season: UCB with per-spot empirical variance (UCB-V style)."""

import json
import math
import sys


class Strategy:
    def __init__(self, n_spots, n_casts):
        self.n_spots = n_spots
        self.n_casts = n_casts
        self.n = [0] * n_spots
        self.s = [0.0] * n_spots
        self.s2 = [0.0] * n_spots
        self.t = 0
        self.c = 0.5  # exploration strength

    def choose(self):
        for i in range(self.n_spots):
            if self.n[i] == 0:
                return i
        log_t = math.log(self.t + 1)
        best, best_v = 0, -1e18
        for i in range(self.n_spots):
            n = self.n[i]
            mean = self.s[i] / n
            var = max(self.s2[i] / n - mean * mean, 0.0)
            bonus = math.sqrt(2.0 * var * log_t / n) + 3.0 * 20.0 * log_t / n * 0.1
            v = mean + self.c * bonus
            if v > best_v:
                best, best_v = i, v
        return best

    def update(self, spot, catch):
        self.n[spot] += 1
        self.s[spot] += catch
        self.s2[spot] += catch * catch
        self.t += 1


def main():
    with open("test-input.json") as f:
        rules = json.load(f)

    for _day in range(rules["n_days"]):
        agent = Strategy(rules["n_spots"], rules["n_casts"])
        for _cast in range(rules["n_casts"]):
            spot = agent.choose()
            print(spot, flush=True)
            line = sys.stdin.readline()
            if not line:
                return
            agent.update(spot, float(line))


if __name__ == "__main__":
    main()
