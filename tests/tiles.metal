#define GEMM_TILE 64
#define BITS 3
#define GROUP 64
#define SPLIT 0

inline half kv_read(device const half* row, uint i) {
    return row[i];
}
inline half2 kv_pair(device const half* row, uint i) {
    return half2(row[i], row[i+1]);
}
