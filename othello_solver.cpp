// Exact NxN Othello solver: bitboards + alpha-beta + fixed-size transposition
// table (constant memory) + D4 symmetry + move ordering.
// Usage: solver <N>   (N even, e.g. 4 or 6)
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>
using namespace std;

static int N, NN;
static uint64_t FULLMASK;
static int PERM[8][64];
static int WEIGHT[64];
static const int DR[8] = {-1,-1,-1, 0, 0, 1, 1, 1};
static const int DC[8] = {-1, 0, 1,-1, 1,-1, 0, 1};
static long long nodes = 0;

static inline int IDX(int r,int c){ return r*N + c; }

static uint64_t flips(uint64_t bb, uint64_t ob, int s){
    int r = s / N, c = s % N;
    uint64_t f = 0;
    for(int d=0; d<8; d++){
        uint64_t line = 0;
        int rr = r+DR[d], cc = c+DC[d];
        while(rr>=0 && rr<N && cc>=0 && cc<N){
            uint64_t m = 1ULL << IDX(rr,cc);
            if(ob & m){ line |= m; rr += DR[d]; cc += DC[d]; }
            else if(bb & m){ if(line) f |= line; break; }
            else break;
        }
    }
    return f;
}

static uint64_t legalmoves(uint64_t bb, uint64_t ob){
    uint64_t empty = FULLMASK & ~(bb|ob), moves = 0, e = empty;
    while(e){ int s = __builtin_ctzll(e); e &= e-1; if(flips(bb,ob,s)) moves |= 1ULL<<s; }
    return moves;
}

static void canonical(uint64_t b, uint64_t w, uint64_t &cb, uint64_t &cw){
    cb = b; cw = w;
    for(int t=1; t<8; t++){
        uint64_t tb=0, tw=0, x;
        x=b; while(x){ int i=__builtin_ctzll(x); x&=x-1; tb |= 1ULL<<PERM[t][i]; }
        x=w; while(x){ int i=__builtin_ctzll(x); x&=x-1; tw |= 1ULL<<PERM[t][i]; }
        if(tb < cb || (tb==cb && tw < cw)){ cb=tb; cw=tw; }
    }
}

struct TT { uint64_t cb, cw; int16_t value; int8_t player, passed, flag; };
static vector<TT> tt;
static uint64_t TTMASK;

static inline uint64_t mix(uint64_t cb, uint64_t cw, int pl, int ps){
    uint64_t h = cb*0x9E3779B97F4A7C15ULL ^ (cw+1)*0xC2B2AE3D27D4EB4FULL ^ (uint64_t)(pl*131 + ps*17);
    h ^= h>>29; h *= 0xBF58476D1CE4E5B9ULL; h ^= h>>32;
    return h & TTMASK;
}

static int negamax(uint64_t black, uint64_t white, int player, int alpha, int beta, int passed){
    nodes++;
    if((nodes & ((1<<22)-1)) == 0) fprintf(stderr,"  ...%lldM nodes\n", nodes>>20), fflush(stderr);
    uint64_t bb = player==0 ? black : white;
    uint64_t ob = player==0 ? white : black;
    uint64_t cb, cw; canonical(black, white, cb, cw);
    uint64_t k = mix(cb, cw, player, passed);
    TT &e = tt[k];
    int alpha0 = alpha;
    if(e.cb==cb && e.cw==cw && e.player==player && e.passed==passed && (cb|cw)){
        if(e.flag==0) return e.value;
        else if(e.flag==1){ if(e.value>alpha) alpha=e.value; }
        else { if(e.value<beta) beta=e.value; }
        if(alpha>=beta) return e.value;
    }
    uint64_t moves = legalmoves(bb, ob);
    if(!moves){
        if(passed){ int d = __builtin_popcountll(black) - __builtin_popcountll(white); return player==0 ? d : -d; }
        return -negamax(black, white, player^1, -beta, -alpha, 1);
    }
    int mv[64], nm=0; uint64_t mm=moves;
    while(mm){ int s=__builtin_ctzll(mm); mm&=mm-1; mv[nm++]=s; }
    sort(mv, mv+nm, [](int a,int b){ return WEIGHT[a] > WEIGHT[b]; });
    int best = -100000;
    for(int i=0;i<nm;i++){
        int s = mv[i];
        uint64_t f = flips(bb, ob, s);
        uint64_t nbb = bb | (1ULL<<s) | f, nob = ob & ~f;
        uint64_t nblack = player==0 ? nbb : nob, nwhite = player==0 ? nob : nbb;
        int v = -negamax(nblack, nwhite, player^1, -beta, -alpha, 0);
        if(v>best) best=v;
        if(best>alpha) alpha=best;
        if(alpha>=beta) break;
    }
    e.cb=cb; e.cw=cw; e.player=player; e.passed=passed; e.value=(int16_t)best;
    e.flag = (best<=alpha0) ? 2 : (best>=beta ? 1 : 0);
    return best;
}

int main(int argc, char** argv){
    N = argc>1 ? atoi(argv[1]) : 6;
    NN = N*N;
    FULLMASK = (NN>=64) ? ~0ULL : ((1ULL<<NN)-1);
    int funcs = 8;
    for(int t=0;t<funcs;t++)
        for(int r=0;r<N;r++) for(int c=0;c<N;c++){
            int nr,nc;
            switch(t){
                case 0: nr=r; nc=c; break;
                case 1: nr=c; nc=N-1-r; break;
                case 2: nr=N-1-r; nc=N-1-c; break;
                case 3: nr=N-1-c; nc=r; break;
                case 4: nr=r; nc=N-1-c; break;
                case 5: nr=N-1-r; nc=c; break;
                case 6: nr=c; nc=r; break;
                default: nr=N-1-c; nc=N-1-r; break;
            }
            PERM[t][IDX(r,c)] = nr*N+nc;
        }
    for(int r=0;r<N;r++) for(int c=0;c<N;c++){
        bool corner = (r==0||r==N-1) && (c==0||c==N-1);
        bool xsq = (r==1||r==N-2) && (c==1||c==N-2);
        bool edge = (r==0||r==N-1||c==0||c==N-1);
        WEIGHT[IDX(r,c)] = corner?100 : (xsq?-50 : (edge?20:0));
    }
    // transposition table: 2^bits entries. Pass as argv[2]; bigger = fewer
    // recomputes but more RAM. Each entry ~24 bytes: 2^27=~3.2GB, 2^28=~6.4GB.
    uint64_t bits = argc>2 ? (uint64_t)atoi(argv[2]) : 27;
    fprintf(stderr, "TT: 2^%llu = %llu entries (~%.1f GB)\n",
            (unsigned long long)bits, (unsigned long long)(1ULL<<bits),
            (double)((1ULL<<bits)*sizeof(TT))/1e9);
    tt.assign(1ULL<<bits, TT{0,0,0,0,0,0});
    TTMASK = (1ULL<<bits) - 1;

    int c = N/2;
    uint64_t black = (1ULL<<IDX(c-1,c)) | (1ULL<<IDX(c,c-1));
    uint64_t white = (1ULL<<IDX(c-1,c-1)) | (1ULL<<IDX(c,c));

    int v = negamax(black, white, 0, -100000, 100000, 0);
    const char* who = v>0 ? "BLACK (1st player)" : (v<0 ? "WHITE (2nd player)" : "DRAW");
    printf("%dx%d: black-white = %+d  -> %s, margin %d   (nodes=%lld)\n", N, N, v, who, abs(v), nodes);
    return 0;
}
