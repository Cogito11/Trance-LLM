#include <functional>

// Inference has one sequence. Keep K and V for each layer and reuse the
// intermediate buffers across layers, processing long prompts in chunks.
static Cache inference_cache(const Config *c) {
    Cache z = {};
    z.R = c->ctx < 128 ? c->ctx : 128;
    size_t rows = z.R, td = rows * c->d, tf = rows * c->ff;
    size_t kv = (size_t)c->layers * c->ctx * c->d;
    CUDA_CHECK(cudaMalloc(&z.k, kv*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&z.v, kv*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&z.prob, rows*c->heads*c->ctx*sizeof(float)));
    for (float **p : {&z.x, &z.n1, &z.q, &z.att, &z.ap, &z.r, &z.n2, &z.fo})
        CUDA_CHECK(cudaMalloc(p,td*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&z.h, tf*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&z.a, tf*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&z.mean1, rows*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&z.inv1, rows*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&z.d_ids, rows*sizeof(int)));
    CUDA_CHECK(cudaMalloc(&z.logits, (size_t)c->vocab*sizeof(float)));
    return z;
}

// Query row i can see all earlier chunks plus rows [0,i] of this chunk.
__global__ void k_decode_softmax(float *prob, int rows, int total) {
    int row = blockIdx.x;
    int visible = total - rows + row % rows + 1;
    float *p = prob + (size_t)row*total;
    __shared__ float partial[128];
    int t = threadIdx.x;
    float high = -FLT_MAX;
    for (int j=t; j<visible; j+=128) high = fmaxf(high,p[j]);
    partial[t] = high;
    __syncthreads();
    for (int stride=64; stride; stride/=2) {
        if (t<stride) partial[t] = fmaxf(partial[t],partial[t+stride]);
        __syncthreads();
    }
    high = partial[0];
    __syncthreads();
    float sum = 0;
    for (int j=t; j<total; j+=128) {
        p[j] = j < visible ? expf(p[j]-high) : 0.f;
        sum += p[j];
    }
    partial[t] = sum;
    __syncthreads();
    for (int stride=64; stride; stride/=2) {
        if (t<stride) partial[t] += partial[t+stride];
        __syncthreads();
    }
    for (int j=t; j<visible; j+=128) p[j] /= partial[0];
}

// Only the new queries are evaluated. Each batch in these GEMMs is a head.
// K and V use [position, head, channel], probabilities [head, query, key].
static void decode_attention(Cache *z, float *k, float *v, int rows, int total, int d, int heads) {
    int width = d / heads;
    long long stride = (long long)rows*total;
    float scale = 1.f/sqrtf((float)width), zero = 0.f, one = 1.f;
    CUBLAS_CHECK(cublasSgemmStridedBatched(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, total, rows, width,
        &scale,k,d,width,z->q,d,width,&zero,z->prob,total,stride,heads));
    k_decode_softmax<<<rows*heads,128>>>(z->prob,rows,total);
    CUBLAS_CHECK(cublasSgemmStridedBatched(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, width, rows, total,
        &one,v,d,width,z->prob,total,stride,&zero,z->att,d,width,heads));
}

// [0, prefix) has already been processed for this request. Always reset
// prefix on a new request or a sliding window (learned absolute positions).
static void decode(Model *m, const Config *c, Cache *z, const int *ids, int prefix, int count,
                   const std::function<void(int)> &progress = {}) {
    CHECK(prefix>=0 && prefix<count && count<=c->ctx,"invalid decode range");
    const int d = c->d;
    int rows = 0;
    while (prefix < count) {
        rows = count-prefix < z->R ? count-prefix : z->R;
        size_t offset = (size_t)prefix*d;
        CUDA_CHECK(cudaMemcpy(z->d_ids,ids+prefix,rows*sizeof(int),cudaMemcpyHostToDevice));
        // The previous batch has been submitted. No extra device synchronization.
        if (prefix && progress) progress(prefix);
        k_embed<<<gs(rows*d,256),256>>>(m->tok.w,m->pos.w+offset,z->x,z->d_ids,rows,rows,d);
        for (int l=0; l<c->layers; ++l) {
            size_t base = (size_t)l*c->ctx*d;
            float *k=z->k+base, *v=z->v+base;
            layernorm(z->x,z->n1,z->mean1,z->inv1,rows,d,P(m,l,0),P(m,l,1));
            linear(z->n1,z->q,rows,d,d,P(m,l,2),P(m,l,3));
            linear(z->n1,k+offset,rows,d,d,P(m,l,4),P(m,l,5));
            linear(z->n1,v+offset,rows,d,d,P(m,l,6),P(m,l,7));
            decode_attention(z,k,v,rows,prefix+rows,d,c->heads);
            linear(z->att,z->ap,rows,d,d,P(m,l,8),P(m,l,9));
            k_add<<<gs(rows*d,256),256>>>(z->r,z->x,z->ap,rows*d);
            layernorm(z->r,z->n2,z->mean1,z->inv1,rows,d,P(m,l,10),P(m,l,11));
            linear(z->n2,z->h,rows,d,c->ff,P(m,l,12),P(m,l,13));
            k_gelu<<<gs(rows*c->ff,256),256>>>(z->a,z->h,rows*c->ff);
            linear(z->a,z->fo,rows,c->ff,d,P(m,l,14),P(m,l,15));
            k_add<<<gs(rows*d,256),256>>>(z->x,z->r,z->fo,rows*d);
        }
        prefix += rows;
    }
    // Sampling only consumes the final position.
    layernorm(z->x+(size_t)(rows-1)*d,z->n1,z->mean1,z->inv1,1,d,&m->lnfg,&m->lnfb);
    linear(z->n1,z->logits,1,d,c->vocab,&m->headw,&m->headb);
    CUDA_KCHECK();
}
