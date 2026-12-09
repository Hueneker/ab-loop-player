/*
Guitar view engine for the web player.
- Guitar notes: high-resolution guitar transcription (X. Riley, D. Edwards, S. Dixon; checkpoint "guitar-gaps"
  from xavriley/hf_midi_transcription, MIT), a model in the style of Q. Kong et al.'s high-resolution piano
  transcription (piano_transcription_inference, MIT). Converted to ONNX (fp16 storage) for onnxruntime-web;
  the regression post-processing below is a JavaScript port of piano_transcription_inference/utilities.py
  and piano_vad.py.
- Bass root: YIN pitch tracking on the separated bass track.
- Chord names: guitar pitch classes read against the bass root (3rd + 7th/6th decide the quality).
*/
(function(root){
const SR=16000,SEG=160000,FPS=100,NC=88,BEGIN=21,NPART=8;
async function load(ort,base,opt={}){
  const get=async u=>new Uint8Array(await (await fetch(base+u)).arrayBuffer());
  const ps=await Promise.all(Array.from({length:NPART},(_,i)=>get('gtr_model_'+String(i).padStart(2,'0')+'.bin')));
  const m=new Uint8Array(ps.reduce((a,p)=>a+p.length,0));let o=0;for(const p of ps){m.set(p,o);o+=p.length}
  let net=null,ep='wasm';
  // the CPU (wasm) path is ~10x faster than WebGPU for this GRU model, so WebGPU is used only if asked for explicitly
  if(opt.gpu==='force'){try{net=await ort.InferenceSession.create(m,{executionProviders:['webgpu'],graphOptimizationLevel:'all'});ep='webgpu'}catch(e){net=null}}
  if(!net)net=await ort.InferenceSession.create(m,{executionProviders:['wasm'],graphOptimizationLevel:'all'});
  return {net,ort,ep};
}
// ---- Kong-style regression post-processing (port) ----
function binarize(reg,T,thr,nb){ // reg: Float32Array T*NC  -> {bin:Uint8Array, shift:Float32Array}
  const bin=new Uint8Array(T*NC),sh=new Float32Array(T*NC);
  for(let k=0;k<NC;k++)for(let n=nb;n<T-nb;n++){const x=i=>reg[i*NC+k],v=x(n);if(!(v>thr))continue;
    let mono=true;for(let i=0;i<nb;i++){if(x(n-i)<x(n-i-1))mono=false;if(x(n+i)<x(n+i+1))mono=false}
    if(!mono)continue;bin[n*NC+k]=1;
    sh[n*NC+k]=x(n-1)>x(n+1)?(x(n+1)-x(n-1))/(v-x(n+1))/2:(x(n+1)-x(n-1))/(v-x(n-1))/2}
  return {bin,sh};
}
function detect(frame,on,off,T,frameThr){
  const out=[];
  for(let k=0;k<NC;k++){let bgn=null,fd=null,oo=null;const tup=[];
    for(let i=0;i<T;i++){
      if(on.bin[i*NC+k]===1){if(bgn){tup.push([bgn,Math.max(i-1,0),on.sh[bgn*NC+k],0]);fd=null;oo=null}bgn=i}
      if(bgn&&i>bgn){
        if(frame[i*NC+k]<=frameThr&&!fd)fd=i;
        if(off.bin[i*NC+k]===1&&!oo)oo=i;
        if(fd){const fin=(oo&&oo-bgn>fd-oo)?oo:fd;tup.push([bgn,fin,on.sh[bgn*NC+k],off.sh[fin*NC+k]]);bgn=null;fd=null;oo=null}
        if(bgn&&(i-bgn>=600||i===T-1)){const fin=i;tup.push([bgn,fin,on.sh[bgn*NC+k],off.sh[fin*NC+k]]);bgn=null;fd=null;oo=null}
      }}
    for(const t of tup)out.push({t0:+((t[0]+t[2])/FPS).toFixed(3),t1:+((t[1]+t[3])/FPS).toFixed(3),p:k+BEGIN});
  }
  return out.sort((a,b)=>a.t0-b.t0||a.p-b.p);
}
// mono 16 kHz Float32Array -> guitar notes
async function transcribe(S,a,onProg,cancelled,thr={on:0.3,off:0.3,frame:0.1}){
  const {net,ort}=S,n=a.length,L=Math.ceil(n/SEG)*SEG,x=new Float32Array(L);x.set(a);
  const starts=[];for(let p=0;p+SEG<=L;p+=SEG/2)starts.push(p);
  const T=SEG/SEG*1001,keep=[];   // frames per segment output: 1001 (last one dropped when deframing)
  const outs={on:[],off:[],fr:[]};
  for(let i=0;i<starts.length;i++){if(cancelled&&cancelled())throw new Error('cancel');
    const r=await net.run({wave:new ort.Tensor('float32',x.slice(starts[i],starts[i]+SEG),[1,SEG])});
    outs.on.push(r.onset.data);outs.off.push(r.offset.data);outs.fr.push(r.frame.data);
    for(const k of ['onset','offset','frame'])r[k].dispose&&r[k].dispose();
    onProg&&onProg((i+1)/starts.length);await new Promise(z=>setTimeout(z,0))}
  // deframe: first segment keeps 0..75%, middle ones 25..75%, last one 25..end (of 1000 frames)
  const N=starts.length,S1=1000,q1=S1*0.25,q3=S1*0.75;
  const parts=[];for(let i=0;i<N;i++){const a0=i===0?0:q1,a1=i===N-1?S1:q3;parts.push([i,a0,a1])}
  if(N===1)parts[0]=[0,0,S1];
  const TT=parts.reduce((s,[,a0,a1])=>s+a1-a0,0);
  const cat=arr=>{const o=new Float32Array(TT*NC);let w=0;for(const [i,a0,a1] of parts){o.set(arr[i].subarray(a0*NC,a1*NC),w);w+=(a1-a0)*NC}return o};
  const on=cat(outs.on),off=cat(outs.off),fr=cat(outs.fr);
  const notes=detect(fr,binarize(on,TT,thr.on,2),binarize(off,TT,thr.off,4),TT,thr.frame);
  return notes.filter(z=>z.t0<n/SR);
}
// ---- bass: YIN on the bass track -> notes ----
function yinNotes(a,sr,fmin=30,fmax=400){
  const W=Math.round(sr*0.09),hop=Math.round(sr*0.0116),tmin=Math.floor(sr/fmax),tmax=Math.ceil(sr/fmin),d=new Float32Array(tmax+1);
  const midi=[];let rmsMax=1e-9;const rmsA=[];
  for(let s=0;s+W+tmax<a.length;s+=hop){let e=0;for(let i=0;i<W;i++)e+=a[s+i]*a[s+i];rmsA.push(Math.sqrt(e/W));}
  for(const r of rmsA)if(r>rmsMax)rmsMax=r;
  let fi=0;
  for(let s=0;s+W+tmax<a.length;s+=hop,fi++){
    if(rmsA[fi]<rmsMax*0.03){midi.push(-1);continue}
    for(let t=1;t<=tmax;t++){let x=0;for(let i=0;i<W;i++){const v=a[s+i]-a[s+i+t];x+=v*v}d[t]=x}
    let run=0,best=-1;for(let t=1;t<=tmax;t++){run+=d[t];const cm=d[t]*t/(run||1);if(t>=tmin&&cm<0.12){let u=t;while(u+1<=tmax&&d[u+1]*(u+1)/(run+d[u+1])<cm&&d[u+1]<d[u])u++;best=u;break}}
    if(best<0){midi.push(-1);continue}
    const t0=best,b0=t0>1?d[t0-1]:d[t0],b2=t0<tmax?d[t0+1]:d[t0],den=b0+b2-2*d[t0],tt=den?t0+(b0-b2)/(2*den):t0;
    midi.push(Math.round(69+12*Math.log2(sr/tt/440)))}
  // median-of-5 smoothing, then runs of >= 60 ms
  const sm=midi.map((v,i)=>{const w=midi.slice(Math.max(0,i-2),i+3).filter(x=>x>0).sort((p,q)=>p-q);return v>0&&w.length>=3?w[w.length>>1]:v});
  const notes=[],fs=hop/sr;let i=0;
  while(i<sm.length){let j=i;while(j<sm.length&&sm[j]===sm[i])j++;if(sm[i]>0&&(j-i)*fs>=0.06)notes.push({t0:+(i*fs).toFixed(3),t1:+(j*fs).toFixed(3),p:sm[i]});i=j}
  return notes;
}
// ---- chord naming against the bass root ----
const NM=['C','D♭','D','E♭','E','F','G♭','G','A♭','A','B♭','B'];
const Q=[['maj7',[4,11],[7]],['7',[4,10],[7]],['m7',[3,10],[7]],['m7♭5',[3,10],[6]],['dim7',[3,9],[6]],['6',[4,9],[7]],['m6',[3,9],[7]],['mMaj7',[3,11],[7]],['7sus4',[5,10],[7]],['',[4],[7]],['m',[3],[7]]];
const TENS={1:1,2:1,3:.5,5:.6,6:.6,8:.6,9:.7};
function nameFor(pcs,r){
  const iv=[...pcs].map(p=>(p-r+12)%12);let best=null;
  for(const [q,core,opt] of Q){let s=0;for(const c of core)s+=iv.includes(c)?3:-4;for(const o of opt)if(iv.includes(o))s+=1;
    for(const x of iv){if(x===0||core.includes(x)||opt.includes(x))continue;if((q==='6'||q==='m6')&&x===9)continue;s-=(TENS[x]!=null?.3:1.5)}
    s-=core.length===1?1.2:0;if(!best||s>best.s)best={s,q}}
  return best.s<2?null:NM[r]+best.q;
}
/* chord segments: guitar hits are grouped into voicings (same pitch classes = same chord);
   the root is the bass note sounding when the voicing starts (bass usually plays the root on the change). */
function chordTrack(G,B,dur){
  const hits=[];for(const n of G){const h=hits[hits.length-1];if(h&&n.t0-h.t<0.06)h.ps.push(n.p);else hits.push({t:n.t0,ps:[n.p]})}
  const key=h=>[...new Set(h.ps.map(p=>p%12))].sort((a,b)=>a-b).join(',');
  const vs=[];for(const h of hits){if(new Set(h.ps.map(p=>p%12)).size<2)continue;const k=key(h),l=vs[vs.length-1];if(l&&l.k===k)continue;vs.push({k,t0:h.t,ps:h.ps})}
  const bassAt=t=>{let bn=null;for(const n of B){if(n.t0>t+0.15)break;if(n.t1>t-0.05)bn=n}return bn};
  const segs=[];
  vs.forEach((v,i)=>{const t1=i+1<vs.length?vs[i+1].t0:dur;const bn=bassAt(v.t0);
    let r=bn?bn.p%12:null;
    if(r==null){const cnt={};for(const n of B){if(n.t1<v.t0||n.t0>t1)continue;const w=Math.min(n.t1,t1)-Math.max(n.t0,v.t0);cnt[n.p%12]=(cnt[n.p%12]||0)+w}
      const e=Object.entries(cnt).sort((a,b)=>b[1]-a[1])[0];if(e)r=+e[0]}
    const pcs=new Set(v.ps.map(p=>p%12));const c=r!=null?nameFor(pcs,r):null;if(!c)return;
    const l=segs[segs.length-1];if(l&&l.c===c)l.t1=t1;else segs.push({c,t0:v.t0,t1})});
  return segs;
}
function nameAt(track,t){let c=null;for(const s of track){if(s.t0>t+0.03)break;c=s}return c&&t<c.t1+0.5?c.c:null}
// fretboard placement: one note per string, smallest stretch, near the previous hand position
const OPEN=[64,59,55,50,45,40];
function place(ps,prev=5){ps=[...new Set(ps)].sort((a,b)=>b-a).slice(0,6);let best=null;
  const rec=(i,used,acc)=>{if(i===ps.length){const fr=acc.map(x=>x.f).filter(f=>f>0),sp=fr.length?Math.max(...fr)-Math.min(...fr):0,pos=fr.length?Math.min(...fr):prev;
      const c=sp*10+Math.abs(pos-prev)*1.5+pos*0.2+(sp>4?100:0);if(!best||c<best.c)best={c,acc:[...acc]};return}
    for(let s=0;s<6;s++){if(used&(1<<s))continue;const f=ps[i]-OPEN[s];if(f<0||f>17)continue;if(acc.length&&s<acc[acc.length-1].s)continue;acc.push({s,f,p:ps[i]});rec(i+1,used|(1<<s),acc);acc.pop()}};
  rec(0,0,[]);return best?best.acc:[]}
root.GT={load,transcribe,yinNotes,nameAt,chordTrack,place,SR};
})(typeof window!=='undefined'?window:globalThis);
