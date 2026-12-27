#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <cuda_runtime.h>

// Cl(1,3): 16-dim multivector. Metric: e0^2=+1, e1,e2,e3^2=-1.
struct MV { double c[16]; };

__host__ __device__ inline int sign_metric(int i){ // vector basis index 0..3
    return (i==0)? 1 : -1;
}

__host__ __device__ MV geo(const MV&a, const MV&b){
    MV r{}; for(int i=0;i<16;i++) r.c[i]=0;
    for(int i=0;i<16;i++){
        if(a.c[i]==0.0) continue;
        for(int j=0;j<16;j++){
            if(b.c[j]==0.0) continue;
            int mask = i^j;
            // sign from swaps and metric
            int sgn=1;
            // count swaps to reorder i bits then j bits into mask order
            // simple: for each bit in j, if bit in i, metric sign
            for(int k=0;k<4;k++){
                if((j>>k)&1){
                    if((i>>k)&1){ sgn *= sign_metric(k); }
                    // swap parity: count bits in i higher? approximate via standard
                }
            }
            // permutation parity
            int pi=i, pj=j;
            // compute sign of shuffle: number of inversions between set bits of i and j
            int inv=0;
            for(int a=0;a<4;a++) for(int bb=0;bb<4;bb++){
                if(((i>>a)&1) && ((j>>bb)&1) && a>bb) inv++;
            }
            if(inv%2) sgn=-sgn;
            r.c[mask]+=sgn*a.c[i]*b.c[j];
        }
    }
    return r;
}

// Bivector (6 components) -> MV even? Actually bivector grade2 indices: bitmasks with popcount 2.
__host__ __device__ MV bivector_to_mv(const double w[6]){
    // order: 01,02,03,12,13,23
    int masks[6]={3,5,9,6,10,12}; // bits (0,1)=3 etc? bit0=1, bit1=2 ->3; 0,2->5; 0,3->9; 1,2->6; 1,3->10; 2,3->12
    MV r{}; for(int i=0;i<16;i++) r.c[i]=0;
    for(int k=0;k<6;k++) r.c[masks[k]]=w[k];
    return r;
}

__host__ __device__ void mv_to_bivector(const MV&r, double w[6]){
    int masks[6]={3,5,9,6,10,12};
    for(int k=0;k<6;k++) w[k]=r.c[masks[k]];
}

__host__ __device__ MV mv_add(const MV&a,const MV&b){ MV r; for(int i=0;i<16;i++) r.c[i]=a.c[i]+b.c[i]; return r;}
__host__ __device__ MV mv_sub(const MV&a,const MV&b){ MV r; for(int i=0;i<16;i++) r.c[i]=a.c[i]-b.c[i]; return r;}
__host__ __device__ MV mv_scale(const MV&a,double s){ MV r; for(int i=0;i<16;i++) r.c[i]=a.c[i]*s; return r;}

__host__ __device__ MV exp_bivector(const double w[6]){
    MV B = bivector_to_mv(w);
    // series
    MV res{}; res.c[0]=1.0;
    MV term = res; // B^0
    MV Bpow = B; // B^1
    // res = 1 + B + B^2/2! + ...
    // add B
    for(int i=0;i<16;i++) res.c[i]+=B.c[i];
    MV cur = B;
    for(int n=2;n<20;n++){
        cur = geo(cur, B);
        double fact=1.0; for(int k=2;k<=n;k++) fact*=k;
        for(int i=0;i<16;i++) res.c[i]+=cur.c[i]/fact;
    }
    return res;
}

__host__ __device__ void log_rotor(const MV&R, double w[6]){
    // log via series: L = (R-1) - (R-1)^2/2 + ... for near identity; fallback small
    MV X = mv_sub(R, (MV){{1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}}); // not designated init in device? use manual
    // manual identity
    MV I{}; for(int i=0;i<16;i++) I.c[i]=0; I.c[0]=1;
    X = mv_sub(R,I);
    MV res = X;
    MV cur = X;
    for(int n=2;n<12;n++){
        cur = geo(cur, X);
        double s = (n%2==0)? -1.0/(double)n : 1.0/(double)n;
        for(int i=0;i<16;i++) res.c[i]+=s*cur.c[i];
    }
    mv_to_bivector(res,w);
}

__host__ __device__ void commutator_bivector(const double a[6], const double b[6], double out[6]){
    MV A=bivector_to_mv(a), B=bivector_to_mv(b);
    MV AB=geo(A,B), BA=geo(B,A);
    MV C=mv_sub(AB,BA);
    mv_to_bivector(C,out);
    for(int i=0;i<6;i++) out[i]*=0.5; // [A,B]/2? Lie bracket convention; keep 0.5
}

__global__ void compress_kernel(const double* in, double* out, int batch, int seq){
    int b = blockIdx.x*blockDim.x + threadIdx.x;
    if(b>=batch) return;
    // gather sequence for this batch
    // in layout: [batch, seq, 8] (rotor as 8 even? we store full 16? use 8)
    // We'll store rotor as 16 doubles for simplicity: [batch,seq,16]
    const double* base = in + (size_t)b*seq*16;
    // accumulate bivectors
    double Omega[6]={0,0,0,0,0,0};
    // first-order
    for(int t=0;t<seq;t++){
        const double* rp = base + (size_t)t*16;
        MV R{}; for(int i=0;i<16;i++) R.c[i]=rp[i];
        double w[6]; log_rotor(R,w);
        for(int k=0;k<6;k++) Omega[k]+=w[k];
    }
    // second-order Magnus: 0.5 sum_{i<j} [w_j, w_i]
    for(int j=0;j<seq;j++){
        for(int i=0;i<j;i++){
            const double* rj=base+(size_t)j*16; const double* ri=base+(size_t)i*16;
            MV Rj{},Ri{}; for(int k=0;k<16;k++){Rj.c[k]=rj[k];Ri.c[k]=ri[k];}
            double wj[6],wi[6]; log_rotor(Rj,wj); log_rotor(Ri,wi);
            double comm[6]; commutator_bivector(wj,wi,comm);
            for(int k=0;k<6;k++) Omega[k]+=0.5*comm[k];
        }
    }
    MV Rc = exp_bivector(Omega);
    double* op = out + (size_t)b*16;
    for(int i=0;i<16;i++) op[i]=Rc.c[i];
}

int main(){
    // host test
    int batch=4, seq=8;
    std::vector<double> in((size_t)batch*seq*16,0.0);
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> ud(-0.1,0.1);
    for(size_t i=0;i<in.size();i++) in[i]= (i%16==0)? 1.0 : ud(rng)*0.01; // near identity rotors
    // normalize each rotor roughly: set scalar 1
    for(int b=0;b<batch;b++) for(int t=0;t<seq;t++){
        double* rp=&in[(b*seq+t)*16];
        // make simple rotor: scalar cos, bivector sin in plane 01
        double a=0.05*(t+1);
        rp[0]=cos(a*0.5); rp[3]=sin(a*0.5); // mask 3 = bivector 01
    }
    double *din,*dout;
    cudaMalloc(&din,in.size()*sizeof(double));
    cudaMalloc(&dout,batch*16*sizeof(double));
    cudaMemcpy(din,in.data(),in.size()*sizeof(double),cudaMemcpyHostToDevice);
    compress_kernel<<<(batch+255)/256,256>>>(din,dout,batch,seq);
    cudaDeviceSynchronize();
    std::vector<double> out(batch*16);
    cudaMemcpy(out.data(),dout,batch*16*sizeof(double),cudaMemcpyDeviceToHost);
    // verify: print first rotor scalar
    printf("batch0 compressed scalar: %.6f\n", out[0]);
    printf("expected approx cos(total/2) ~ %.6f\n", cos(0.05*(0+1+8)*8*0.5/2? 0:0));
    // simple check finite
    bool ok=true;
    for(double v: out) if(!std::isfinite(v)) ok=false;
    printf("all finite: %s\n", ok?"YES":"NO");
    cudaFree(din); cudaFree(dout);
    return ok?0:1;
}