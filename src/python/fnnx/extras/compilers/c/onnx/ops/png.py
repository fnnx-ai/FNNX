"""Streaming PNG reader for byte-aligned non-interlaced RGB and grayscale."""

from string import Template

# Signature, IHDR, one IDAT with the zlib envelope and a final block, IEND.
MIN_PNG_BYTES = 8 + 25 + 12 + 8 + 12
# First 318 dynamic code lengths plus a temporary 19-symbol alphabet.
# Afterwards the same words hold the 288- and 32-symbol decoding tables.
PNG_TABLE_WORDS = max(286 + 32 + 16 + 19, (16 + 288) + (16 + 32))


PNG = Template("""\
typedef struct {
    const uint8_t* input;
    const uint8_t* data;
    size_t next, stop, available;
    uint32_t bits, adler_a, adler_b;
    unsigned count, error, window;
    uint8_t* pixels;
    uint16_t* filters;
    size_t stride, written, limit;
} ${png}_stream;

static uint32_t ${png}_crc(const uint8_t* data, size_t count)
{
    uint32_t crc = UINT32_MAX;
    unsigned i;
    while (count--) {
        crc ^= *data++;
        for (i = 0; i < 8; ++i)
            crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320UL : 0);
    }
    return crc ^ UINT32_MAX;
}

static unsigned ${png}_chunks(${png}_stream* s, size_t n,
                             size_t height, size_t width, int format)
{
    const uint8_t* x = s->input;
    size_t pos = 8;
    unsigned channels = 0, palette = 0;
    if (n < $png_min || $read32(x, 0) != 0x89504e47UL || $read32(x+4, 0) != 0x0d0a1a0aUL)
        return 0;
    while (n - pos >= 12) {
        const uint8_t* p = x + pos + 8;
        uint32_t size = $read32(p-8, 0), type = $read32(p-4, 0);
        unsigned i;
        if (size > INT32_MAX || size > n-pos-12 ||
            ${png}_crc(p-4, (size_t)size+4) != $read32(p+size, 0)) return 0;
        for (i = 0; i < 4; ++i) {
            unsigned c = (p-4)[i] & 0xdfu;
            if (c < 65 || c > 90) return 0;
        }
        if (p[-2] & 32) return 0;
        if (type == 0x49484452UL) { /* IHDR */
            if (pos != 8 || size != 13 || $read32(p, 0) != width ||
                $read32(p+4, 0) != height || width > INT32_MAX || height > INT32_MAX ||
                p[8] != 8 || p[10] || p[11] || p[12]) return 0;
            if (p[9] == 0) channels = 1;
            else if (p[9] == 2 && format != 1) channels = 3;
            else return 0;
        } else if (!channels) return 0;
        else if (type == 0x504c5445UL) { /* PLTE */
            if (channels == 1 || palette || s->next || !size || size > 768 || size%3)
                return 0;
            palette = 1;
        } else if (type == 0x49444154UL) { /* consecutive IDAT chunks */
            if (!s->next) s->next = pos;
            else if (s->stop != pos) return 0;
            s->stop = pos + 12 + size;
        } else if (type == 0x49454e44UL) { /* IEND */
            if (!s->next || size || n-pos != 12) return 0;
            return channels;
        } else if (!(p[-4] & 32) || type == 0x74524e53UL || type == 0x6163544cUL ||
                   type == 0x6663544cUL || type == 0x66644154UL) {
            /* Unknown critical chunk, transparency or animation. */
            return 0;
        }
        pos += 12 + size;
    }
    return 0;
}

static int ${png}_available(${png}_stream* s)
{
    while (!s->available && s->next < s->stop) {
        const uint8_t* header = s->input + s->next;
        uint32_t size;
        if (s->stop - s->next < 12) return 0;
        size = $read32(header, 0);
        if (size > INT32_MAX || size > s->stop - s->next - 12) return 0;
        s->data = header + 8;
        s->available = size;
        s->next += size + 12;
    }
    return s->available != 0;
}

static unsigned ${png}_take(${png}_stream* s, unsigned n)
{
    unsigned value;
    while (s->count < n) {
        if (!${png}_available(s)) {
            s->error = 1;
            return 0;
        }
        s->bits |= (uint32_t)*s->data++ << s->count;
        --s->available;
        s->count += 8;
    }
    value = (unsigned)(s->bits & ((1UL << n) - 1));
    s->bits >>= n;
    s->count -= n;
    return value;
}

/* Canonical code counts followed by symbols in length and symbol order.
   The only incomplete alphabets permitted are one-bit singletons and an
   empty distance alphabet (literal-only block). Kinds 0, 1, 2 denote
   code lengths, literals/lengths and distances respectively. */
static int ${png}_tree(uint16_t* table, unsigned n, int kind)
{
    uint16_t offset[16], *symbols = table + 16;
    unsigned i, space = 1, total = 0;
    for (i = 0; i < 16; ++i) table[i] = 0;
    for (i = 0; i < n; ++i) {
        if (symbols[i] > 15) return 1;
        ++table[symbols[i]];
    }
    for (i = 1; i < 16; ++i) {
        space *= 2;
        if (space < table[i]) return 1;
        space -= table[i];
        offset[i] = (uint16_t)total;
        total += table[i];
    }
    if (space && !(kind == 2 && !total) && !(kind && total == 1 && table[1])) return 1;
    /* Keep unread lengths in the low four bits while sorting in place. */
    for (i = 0; i < n; ++i) {
        unsigned length = symbols[i] & 15;
        if (length) symbols[offset[length]++] |= (uint16_t)(i << 4);
    }
    return 0;
}

static unsigned ${png}_symbol(${png}_stream* s, const uint16_t* table)
{
    unsigned i, code = 0, index = 16;
    for (i = 1; i < 16; ++i) {
        code = code * 2 + ${png}_take(s, 1);
        if (code < table[i]) return table[index + code] >> 4;
        code -= table[i];
        index += table[i];
    }
    s->error = 1;
    return 0;
}

static int ${png}_tables(${png}_stream* s, uint16_t* trees, int fixed)
{
    static const uint8_t order[19] = {16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};
    unsigned i, literals = 288, distances = 32;
    if (fixed) {
        for (i = 0; i < 288; ++i)
            trees[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
        for (; i < 320; ++i) trees[i] = 5;
    } else {
        uint16_t* alphabet = trees + 318;
        unsigned codes;
        literals = 257 + ${png}_take(s, 5);
        distances = 1 + ${png}_take(s, 5);
        codes = 4 + ${png}_take(s, 4);
        if (s->error || literals > 286) return 1;
        for (i = 0; i < 19; ++i) alphabet[16+i] = 0;
        for (i = 0; i < codes; ++i) alphabet[16+order[i]] = (uint16_t)${png}_take(s, 3);
        if (s->error || ${png}_tree(alphabet, 19, 0)) return 1;
        i = 0;
        while (i < literals + distances) {
            unsigned value = ${png}_symbol(s, alphabet), repeat = 1;
            if (s->error) return 1;
            if (value == 16) {
                if (!i) return 1;
                value = trees[i-1];
                repeat = 3 + ${png}_take(s, 2);
            } else if (value > 16) {
                repeat = value == 17 ? 3 + ${png}_take(s, 3) : 11 + ${png}_take(s, 7);
                value = 0;
            }
            if (s->error || repeat > literals + distances - i) return 1;
            while (repeat--) trees[i++] = (uint16_t)value;
        }
    }
    if (!trees[256]) return 1;
    /* Move the lengths backwards to make room for each alphabet's counts. */
    for (i = distances; i; --i) trees[320+i-1] = trees[literals+i-1];
    for (i = literals; i; --i) trees[16+i-1] = trees[i-1];
    return ${png}_tree(trees, literals, 1) || ${png}_tree(trees + 304, distances, 2);
}

/* Keep four row filter codes in each spare word after the trees. DEFLATE
   can refer to these codes as well as any prior filtered pixel byte. */
static unsigned ${png}_filter(const ${png}_stream* s, size_t row)
{
    return (s->filters[row/4] >> (4*(row%4))) & 15;
}

static uint8_t ${png}_get(const ${png}_stream* s, size_t position)
{
    size_t row = position / s->stride;
    if (position % s->stride == 0) return (uint8_t)${png}_filter(s, row);
    return s->pixels[position - row - 1];
}

static int ${png}_put(${png}_stream* s, uint8_t value)
{
    size_t row = s->written / s->stride;
    if (s->error || s->written == s->limit) return 1;
    if (s->written % s->stride == 0) {
        if (value > 4) return 1;
        if (row%4 == 0) s->filters[row/4] = value;
        else s->filters[row/4] |= (uint16_t)(value << (4*(row%4)));
    } else s->pixels[s->written - row - 1] = value;
    ++s->written;
    s->adler_a += value;
    if (s->adler_a >= 65521u) s->adler_a -= 65521u;
    s->adler_b += s->adler_a;
    if (s->adler_b >= 65521u) s->adler_b -= 65521u;
    return 0;
}

static int ${png}_block(${png}_stream* s, const uint16_t* trees)
{
    for (;;) {
        unsigned code = ${png}_symbol(s, trees), length, distance, extra;
        if (s->error || code > 285) return 1;
        if (code < 256) {
            if (${png}_put(s, (uint8_t)code)) return 1;
            continue;
        }
        if (code == 256) return 0;
        if (code <= 264) length = code - 254;
        else if (code == 285) length = 258;
        else {
            extra = (code - 261) / 4;
            length = 3 + ((4 + ((code - 265) % 4)) << extra) + ${png}_take(s, extra);
            if (length > 257) return 1;
        }
        code = ${png}_symbol(s, trees + 304);
        if (s->error || code > 29) return 1;
        if (code < 4) distance = 1 + code;
        else {
            extra = code / 2 - 1;
            distance = 1 + ((2 + code%2) << extra) + ${png}_take(s, extra);
        }
        if (s->error || distance > s->written || distance > s->window) return 1;
        while (length--) {
            uint8_t value = ${png}_get(s, s->written - distance);
            if (${png}_put(s, value)) return 1;
        }
    }
}

static int ${png}_inflate(${png}_stream* s, uint16_t* trees)
{
    unsigned method = ${png}_take(s, 8);
    unsigned flags = ${png}_take(s, 8);
    unsigned last, i;
    uint32_t checksum = 0;
    if (s->error || (method & 15) != 8 || method > 120 || flags & 32 ||
        (method * 256u + flags) % 31u) return 1;
    s->window = 1u << (8 + (method >> 4));
    s->adler_a = 1;
    do {
        unsigned kind;
        last = ${png}_take(s, 1);
        kind = ${png}_take(s, 2);
        if (s->error || kind == 3) return 1;
        if (kind == 0) {
            unsigned size;
            s->bits = s->count = 0;
            size = ${png}_take(s, 16);
            if ((size ^ ${png}_take(s, 16)) != 65535u || s->error) return 1;
            while (size--) {
                uint8_t value = (uint8_t)${png}_take(s, 8);
                if (${png}_put(s, value)) return 1;
            }
        } else if (${png}_tables(s, trees, kind == 1) ||
                   ${png}_block(s, trees)) return 1;
    } while (!last);
    if (s->written != s->limit) return 1;
    s->bits = s->count = 0;
    for (i = 0; i < 4; ++i) checksum = (checksum << 8) | ${png}_take(s, 8);
    return s->error || ${png}_available(s) || s->next != s->stop ||
           checksum != ((s->adler_b << 16) | s->adler_a);
}

static int ${png}_unfilter(${png}_stream* s, size_t height, unsigned channels)
{
    size_t row, col, stride = s->stride - 1;
    for (row = 0; row < height; ++row) {
        uint8_t* data = s->pixels + row * stride;
        unsigned filter = ${png}_filter(s, row);
        if (!filter) continue;
        for (col = 0; col < stride; ++col) {
            int a = col >= channels ? data[col-channels] : 0;
            int b = row ? (data-stride)[col] : 0;
            int predictor;
            if (filter == 1) predictor = a;
            else if (filter == 2) predictor = b;
            else if (filter == 3) predictor = (a+b)/2;
            else {
                int c = row && col >= channels ? (data-stride)[col-channels] : 0;
                int pa = b-c, pb = a-c, pc = pa+pb;
                if (pa < 0) pa = -pa;
                if (pb < 0) pb = -pb;
                if (pc < 0) pc = -pc;
                predictor = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
            }
            data[col] = (uint8_t)(data[col] + predictor);
        }
    }
    return 0;
}

static int $png(uint8_t* out, const uint8_t* x, size_t n,
                size_t height, size_t width, int format,
                uint16_t* trees)
{
    ${png}_stream state = {0};
    unsigned channels;
    size_t count = height * width;
    state.input = x;
    channels = ${png}_chunks(&state, n, height, width, format);
    if (!channels || width > (SIZE_MAX-1) / channels) return 1;
    state.stride = 1 + width * channels;
    if (height > SIZE_MAX / state.stride) return 1;
    state.limit = height * state.stride;
    state.pixels = out;
    state.filters = trees + $png_words;
    if (${png}_inflate(&state, trees) ||
        ${png}_unfilter(&state, height, channels)) return 1;
    if (channels == 1 && format != 1) {
        while (count) {
            uint8_t gray = out[--count];
            out[3*count] = out[3*count+1] = out[3*count+2] = gray;
        }
    } else if (channels == 3 && format == 4) {
        while (count--) {
            uint8_t red = out[3*count];
            out[3*count] = out[3*count+2];
            out[3*count+2] = red;
        }
    }
    return 0;
}""")
