/*
MIT License

Copyright (c) 2021 Yujia Yan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
/* Transkun piano transcription (Yujia Yan, MIT) — browser port.
   Front-end (multi-window STFT + mel), network via onnxruntime-web, semi-CRF Viterbi decoding and
   segment merging follow transkun 2.0.1 ModelTransformer.transcribe. Refined onset/offset and velocity heads are omitted. */
(function(root){
const FS=44100,HOP=1024,WIN=4096,NB=2049,NM=229,NW=6,D=256,NP=88;
const SEG=Math.ceil(16*FS),PADB=Math.ceil(8*FS),STEP=Math.ceil(8*FS/HOP)*HOP,NF=Math.ceil(SEG/HOP)+1,LAST=Math.round(SEG/HOP),START0=Math.floor(PADB/HOP);
let FE=null;
function parseFE(buf){const f=new Float32Array(buf,0,NW*WIN);const dv=new DataView(buf);let o=NW*WIN*4;const n=dv.getUint32(o,true);o+=4;
  const bin=new Uint16Array(buf.slice(o,o+2*n));o+=2*n;const mel=new Uint16Array(buf.slice(o,o+2*n));o+=2*n;const w=new Float32Array(buf.slice(o,o+4*n));
  // group by mel band
  const rows=Array.from({length:NM},()=>[]);for(let i=0;i<n;i++)rows[mel[i]].push(i);
  const mb=[],mw=[],ms=new Int32Array(NM+1);let k=0;for(let m=0;m<NM;m++){ms[m]=k;for(const i of rows[m]){mb.push(bin[i]);mw.push(w[i]);k++}}ms[NM]=k;
  return {wins:f,mb:Int32Array.from(mb),mw:Float32Array.from(mw),ms}}
// radix-2 complex FFT, N=4096
const N=WIN,LOG=12,rev=new Uint32Array(N),cs=new Float32Array(N/2),sn=new Float32Array(N/2);
for(let i=0;i<N;i++){let r=0;for(let b=0;b<LOG;b++)r|=((i>>b)&1)<<(LOG-1-b);rev[i]=r}
for(let i=0;i<N/2;i++){cs[i]=Math.cos(2*Math.PI*i/N);sn[i]=-Math.sin(2*Math.PI*i/N)}
function fft(re,im){for(let i=0;i<N;i++){const j=rev[i];if(j>i){let t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t}}
  for(let s=2;s<=N;s<<=1){const h=s>>1,st=N/s;for(let i=0;i<N;i+=s)for(let j=0,t=0;j<h;j++,t+=st){const a=i+j,b=a+h,wr=cs[t],wi=sn[t];
    const xr=re[b]*wr-im[b]*wi,xi=re[b]*wi+im[b]*wr;re[b]=re[a]-xr;im[b]=im[a]-xi;re[a]+=xr;im[a]+=xi}}}
// features for one 16 s segment: x0/x1 = channel samples of length SEG (already sliced/padded)
function features(x0,x1){
  const L=(NF-1)*HOP+WIN,p0=new Float32Array(L),p1=new Float32Array(L);p0.set(x0,WIN/2);p1.set(x1,WIN/2);
  // gain normalisation over all frame samples (frames overlap, so weight each sample by how many frames contain it)
  let s=0,ss=0,cnt=0;
  for(let t=0;t<NF;t++){const o=t*HOP;for(let i=0;i<WIN;i++){const a=p0[o+i],b=p1[o+i];s+=a+b;ss+=a*a+b*b}cnt+=2*WIN}
  const mu=s/cnt,sd=Math.sqrt(Math.max(0,(ss-cnt*mu*mu)/(cnt-1))),g=1/(sd+1e-8);
  const out=new Float32Array(NF*NM*NW),re=new Float32Array(N),im=new Float32Array(N),pw=new Float32Array(NB);
  const {wins,mb,mw,ms}=FE,E=1e-5,LE=Math.log(E);
  for(let t=0;t<NF;t++){const o=t*HOP;
    for(let w=0;w<NW;w++){const wo=w*WIN;
      for(let i=0;i<N;i++){const wv=wins[wo+i]*g;re[i]=(p0[o+i]-mu)*wv;im[i]=(p1[o+i]-mu)*wv}
      fft(re,im);
      for(let k=0;k<NB;k++){const j=(N-k)&(N-1);const ar=re[k],ai=im[k],br=re[j],bi=-im[j];
        const lr=(ar+br)/2,li=(ai+bi)/2,rr=(ai-bi)/2,ri=-(ar-br)/2;pw[k]=(lr*lr+li*li+rr*rr+ri*ri)/(2*N)}
      for(let m=0;m<NM;m++){let v=0;for(let z=ms[m];z<ms[m+1];z++)v+=pw[mb[z]]*mw[z];out[(t*NM+m)*NW+w]=(Math.log(v+E)-LE)/(-LE)}}}
  return out}
// semi-CRF Viterbi (backward) for one pitch, S row-major [e*T+b], scaled by (e-b); diag d
function viterbi(S,d,T,start){
  const q=new Float64Array(T),ptr=new Int32Array(T);
  q[T-1]=d[T-1]>0?d[T-1]:0;
  for(let b=T-2;b>=0;b--){let best=q[b+1],sel=-1;
    for(let e=b+1;e<T;e++){const v=q[e]+S[e*T+b]*(e-b);if(v>best){best=v;sel=e-b-1}}
    ptr[b]=sel;q[b]=best+(d[b]>0?d[b]:0)}
  const res=[];let j=start;
  while(j<T-1){const sel=ptr[j];if(d[j]>0)res.push([j,j]);if(sel<0)j++;else{const i=sel+j+1;res.push([j,i]);j=i}}
  if(d[T-1]>0)res.push([T-1,T-1]);
  return res}
async function load(ort,base,opt={}){
  const get=async u=>new Uint8Array(await (await fetch(base+u)).arrayBuffer());
  const NPART=8,parts=Promise.all(Array.from({length:NPART},(_,i)=>get('tk_model.p'+i)));
  const [fe,ps,pair]=await Promise.all([fetch(base+'tk_fe.bin').then(r=>r.arrayBuffer()),parts,get('tk_pair.onnx')]);
  FE=parseFE(fe);const m=new Uint8Array(ps.reduce((a,p)=>a+p.length,0));let o=0;for(const p of ps){m.set(p,o);o+=p.length}
  const so={executionProviders:['wasm'],graphOptimizationLevel:'all'};
  let net=null,ep='wasm';
  if(opt.gpu){try{net=await ort.InferenceSession.create(m,{executionProviders:['webgpu'],graphOptimizationLevel:'all'});ep='webgpu'}catch(e){console.warn('TK webgpu unavailable, using wasm',e);net=null}}
  if(!net)net=await ort.InferenceSession.create(m,so);
  return {net,pair:await ort.InferenceSession.create(pair,so),ort,ep}}
// audio: {ch:[Float32Array,Float32Array], sr:44100}; returns [{t0,t1,p}]
async function transcribe(S_,audio,onProg,isCancelled){
  const {net,pair,ort}=S_,[c0,c1]=audio.ch,n=c0.length,nS=n+2*PADB;
  const at=(c,i)=>{const k=i-PADB;return k>=0&&k<n?c[k]:0};
  const segs=[];for(let i=0;i<nS;i+=STEP)segs.push(i);
  let startPos=new Array(NP).fill(START0);const byP=Array.from({length:NP},()=>[]);const fd=HOP/FS;
  for(let si=0;si<segs.length;si++){const i=segs[si];if(isCancelled&&isCancelled())throw new Error('cancel');
    const x0=new Float32Array(SEG),x1=new Float32Array(SEG);for(let k=0;k<SEG;k++){x0[k]=at(c0,i+k);x1[k]=at(c1,i+k)}
    const feat=features(x0,x1);await new Promise(r=>setTimeout(r,0));
    const o=await net.run({feat:new ort.Tensor('float32',feat,[1,NF,NM,NW])});
    const q=o.q.data,k=o.k.data,dg=o.diag.data,T=NF;
    const beginTime=i/FS-PADB/FS,lastP=new Array(NP).fill(0),evs=[];
    const CH=8;
    for(let p0=0;p0<NP;p0+=CH){const P=Math.min(CH,NP-p0),sz=T*D;
      const r=await pair.run({q:new ort.Tensor('float32',q.slice(p0*sz,(p0+P)*sz),[P,T,D]),k:new ort.Tensor('float32',k.slice(p0*sz,(p0+P)*sz),[P,T,D])});
      const SS=r.S.data;
      for(let pp=0;pp<P;pp++){const p=p0+pp,S=SS.subarray(pp*T*T,(pp+1)*T*T),d=dg.subarray(p*T,(p+1)*T);
        const iv=viterbi(S,d,T,startPos[p]);let lastEnd=0,curLast=0;
        for(const [b,e] of iv){let st=b*fd,en=e*fd;const hasOn=b>0,hasOff=e<LAST;st=Math.max(st,lastEnd);en=Math.max(en,st+1e-8);lastEnd=en;
          evs.push({p,start:st+beginTime,end:en+beginTime,hasOn,hasOff});if(hasOff)curLast=e}
        lastP[p]=curLast}
      r.S.dispose&&r.S.dispose()}
    for(const t of ['q','k','diag'])o[t].dispose&&o[t].dispose();
    startPos=lastP.map(v=>Math.max(v-STEP/HOP,0));
    for(const e of evs){e.start=Math.max(e.start,0);e.end=Math.max(e.end,e.start);const L=byP[e.p];
      if(L.length){const last=L[L.length-1];if(e.start<last.end){if(e.hasOn)L[L.length-1]=e;else{last.hasOff=e.hasOff;last.end=Math.max(e.end,last.end)}continue}}
      if(e.hasOn)L.push(e)}
    onProg&&onProg((si+1)/segs.length)}
  let all=[];for(const L of byP){if(L.length)L[L.length-1].hasOff=true;for(const e of L)if(e.hasOff)all.push(e)}
  all.sort((a,b)=>a.start-b.start||a.end-b.end||a.p-b.p);
  const lastIdx={};const out=[];
  for(const e of all){const j=lastIdx[e.p];if(j!=null&&out[j].end>e.start)out[j].end=e.start;lastIdx[e.p]=out.length;out.push(e)}
  return out.filter(e=>e.start<e.end).map(e=>({t0:+e.start.toFixed(3),t1:+e.end.toFixed(3),p:e.p+21}))}
root.TK={load,transcribe,FS,_features:features,_parseFE:b=>{FE=parseFE(b)}};
})(typeof window!=='undefined'?window:globalThis);
