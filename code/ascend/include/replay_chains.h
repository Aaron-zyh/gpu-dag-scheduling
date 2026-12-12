// Copyright (c) 2026 Yuanhai Zhang and contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <vector>

inline std::vector<int> replayChains(const std::vector<std::vector<int>>& waits) {
    const int count = static_cast<int>(waits.size());
    std::vector<int> successor(count, -1);
    auto match = [&](auto&& self, int step, std::vector<bool>& visited) -> bool {
        for (int pred : waits[step]) {
            if (visited[pred]) continue;
            visited[pred] = true;
            if (successor[pred] < 0 || self(self, successor[pred], visited)) {
                successor[pred] = step;
                return true;
            }
        }
        return false;
    };
    for (int step = 0; step < count; ++step) {
        std::vector<bool> visited(count);
        match(match, step, visited);
    }
    std::vector<int> stream(count, -1);
    int next = 0;
    for (int step = 0; step < count; ++step) {
        if (stream[step] < 0) stream[step] = next++;
        if (successor[step] >= 0) stream[successor[step]] = stream[step];
    }
    return stream;
}
