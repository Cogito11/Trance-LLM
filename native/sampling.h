#pragma once
#include <algorithm>
#include <vector>

struct Candidate { float p; int id; };

// Retain the original top-p semantics: the threshold is measured against
// the whole vocabulary, before renormalizing the retained top-k prefix.
static int sample_token(const float *logits, int vocab, float temp, int topk, float topp,
                        RNG *rng, std::vector<Candidate> &a) {
    if (temp<=0) temp=1e-5f;
    a.resize(vocab);
    float mx=-FLT_MAX, sum=0;
    for (int i=0; i<vocab; ++i) mx=fmaxf(mx,logits[i]/temp);
    for (int i=0; i<vocab; ++i) {
        a[i]={expf(logits[i]/temp-mx),i};
        sum+=a[i].p;
    }
    for (auto &item : a) item.p/=sum;
    int n=topk>0 && topk<vocab ? topk : vocab;
    auto higher=[](const Candidate &x,const Candidate &y) {
        return x.p==y.p ? x.id<y.id : x.p>y.p;
    };
    if (n<vocab) std::nth_element(a.begin(),a.begin()+n,a.end(),higher);
    std::sort(a.begin(),a.begin()+n,higher);
    if (topp>0 && topp<1) {
        float mass=0;
        for (int i=0; i<n; ++i) {
            mass+=a[i].p;
            if (mass>=topp) { n=i+1; break; }
        }
    }
    sum=0;
    for (int i=0; i<n; ++i) sum+=a[i].p;
    float u=frand(rng)*sum, acc=0;
    for (int i=0; i<n; ++i) {
        acc+=a[i].p;
        if (acc>=u) return a[i].id;
    }
    return a[n-1].id;
}
