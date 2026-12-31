// Sorts of floats, alone or with 32 bits of payload, shared by the tree and forest builders: a radix sort, and sorting
// networks for up to 64 items. An item is a float, or eight bytes that start with one.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#pragma GCC visibility push(hidden)
namespace mlx_tree {

#include "_forest_sort_networks.h"

// Sorts 2 <= n <= 64 words; K has room for 64.
inline void sort_keys(std::uint64_t* K, std::ptrdiff_t n) noexcept {
    switch (n) {
        case 2: sort_net_2(K); return;
        case 3: sort_net_3(K); return;
        case 4: sort_net_4(K); return;
        case 5: sort_net_5(K); return;
        case 6: sort_net_6(K); return;
        case 7: sort_net_7(K); return;
        case 8: sort_net_8(K); return;
        case 9: sort_net_9(K); return;
        case 10: sort_net_10(K); return;
        case 11: sort_net_11(K); return;
        case 12: sort_net_12(K); return;
        case 13: sort_net_13(K); return;
        case 14: sort_net_14(K); return;
        case 15: sort_net_15(K); return;
        case 16: sort_net_16(K); return;
        default: break;
    }
    const std::ptrdiff_t N = n <= 24 ? 24 : (n + 7) & ~std::ptrdiff_t(7);
    for (std::ptrdiff_t i = n; i < N; ++i) K[i] = ~std::uint64_t(0);  // +inf padding never moves
    switch (N) {
        case 24: sort_net_24(K); break;
        case 32: sort_net_32(K); break;
        case 40: sort_net_40(K); break;
        case 48: sort_net_48(K); break;
        case 56: sort_net_56(K); break;
        default: sort_net_64(K); break;
    }
}

// An item as a word whose upper half orders like its float (-0.0f equals +0.0f, and a NaN without a sign comes last).
template <class Item>
inline std::uint64_t to_word(const Item& item) noexcept {
    static_assert(std::is_trivially_copyable<Item>::value && (sizeof(Item) == 4 || sizeof(Item) == 8), "item layout");
    std::uint32_t half[2] = {};
    std::memcpy(half, &item, sizeof(Item));
    std::uint32_t bits = half[0];
    if ((bits << 1) == 0u) bits = 0u;
    return (std::uint64_t(bits ^ ((bits >> 31) ? UINT32_MAX : 0x80000000u)) << 32) | half[1];
}

template <class Item>
inline Item from_word(std::uint64_t word) noexcept {
    const auto key = std::uint32_t(word >> 32);
    const std::uint32_t half[2] = {key ^ ((key >> 31) ? 0x80000000u : UINT32_MAX), std::uint32_t(word)};
    Item item;
    std::memcpy(&item, half, sizeof(Item));
    return item;
}

template <int BITS, class Item, class Load>
inline void radix_sort_digits(int n, Item* out, Item* tmp, const Load& argument) {
    const Load load = argument;  // a copy that no store below can change
    constexpr int passes = (32 + BITS - 1) / BITS, bins = 1 << BITS;
    const auto digit = [](const Item& item, int pass) noexcept {
        return std::uint32_t(to_word(item) >> (32 + pass * BITS)) & std::uint32_t(bins - 1);
    };
    std::uint32_t counts[passes][bins];
    std::memset(counts, 0, sizeof(counts));
    // Starts from the buffer that lets the last pass end in `out`.
    Item* src = passes % 2 ? tmp : out;
    Item* dst = passes % 2 ? out : tmp;
    for (int i = 0; i < n; ++i) {
        const Item item = load(i);
        for (int pass = 0; pass < passes; ++pass) ++counts[pass][digit(item, pass)];
        src[i] = item;
    }
    for (int pass = 0; pass < passes; ++pass) {
        std::uint32_t* __restrict count = counts[pass];
        if (count[digit(src[0], pass)] == std::uint32_t(n)) continue;  // all items share this digit
        std::uint32_t start = 0;
        for (int b = 0; b < bins; ++b) {
            const std::uint32_t c = count[b];
            count[b] = start;
            start += c;
        }
        for (int i = 0; i < n; ++i) {
            const Item item = src[i];
            dst[count[digit(item, pass)]++] = item;
        }
        std::swap(src, dst);
    }
    if (src != out) std::memcpy(out, src, std::size_t(n) * sizeof(Item));
}

// Sorts the items load(0), ..., load(n - 1) into `out`, ascending and with equal ones in the order they were loaded in.
// `tmp` has room for n items; load(i) may read out[i]. Short arrays use smaller digits, whose counters cost less.
template <class Item, class Load>
inline void radix_sort(int n, Item* out, Item* tmp, Load load) {
    if (n <= 0) return;
    if (n < 1024) radix_sort_digits<8>(n, out, tmp, load);
    else radix_sort_digits<11>(n, out, tmp, load);
}

// Sorts n items in place, equal ones in any order. `tmp` needs room for n items if there are more than 64.
template <class Item>
inline void sort_items(Item* items, Item* tmp, int n) noexcept {
    if (n > 64) {
        radix_sort(n, items, tmp, [items](int i) noexcept { return items[i]; });
    } else if (n > 1) {
        std::uint64_t K[64];
        for (int i = 0; i < n; ++i) K[i] = to_word(items[i]);
        sort_keys(K, n);
        for (int i = 0; i < n; ++i) items[i] = from_word<Item>(K[i]);
    }
}

}  // namespace mlx_tree
#pragma GCC visibility pop
