"use strict";
const el = id => document.getElementById(id);
const clips = ARCHIVE.clips, parents = ARCHIVE.edges, select = el("clip"), slider = el("time");
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const feature = clips.find(c => c.id === "hop-keyed") || clips[0];
let take = clips[0], frame = 0, playing = !reduced.matches, last = 0, heroFrame = 0;
el("hero-label").textContent=feature.title.toUpperCase();
clips.forEach((c,i) => select.add(new Option(String(i+1).padStart(2,"0")+"  "+c.title, c.id)));
function setPlay(v){playing=v;el("play").ariaLabel=v?"Pause playback":"Play recording";el("play").firstElementChild.src=v?"assets/pause.svg":"assets/play.svg";last=0}
function choose(id){take=clips.find(c=>c.id===id);frame=0;select.value=id;slider.max=take.joints.length-1;
  el("title").textContent=take.title;el("caption").textContent=take.caption;el("seed").textContent=take.seed;
  el("condition").textContent=take.mode;el("skate").textContent=take.skate;el("outcome").textContent=take.note;
  el("take-id").textContent="TAKE "+String(clips.indexOf(take)+1).padStart(2,"0")+" / "+clips.length;redraw()}
function render(canvas,clip,t,hero,overlays=true){
  const W=canvas.clientWidth,H=canvas.clientHeight;if(!W||!H)return;
  const d=Math.min(window.devicePixelRatio||1,2);if(canvas.width!==Math.round(W*d)||canvas.height!==Math.round(H*d)){canvas.width=Math.round(W*d);canvas.height=Math.round(H*d)}
  const c=canvas.getContext("2d");c.setTransform(d,0,0,d,0,0);c.clearRect(0,0,W,H);
  const mob=matchMedia("(max-width:620px)").matches;
  const bounds=clip.bounds||[-1100,1100,-100,2150];
  const scale=Math.min(H*(hero?.38:.43),W*(hero?(mob?.24:.16):.29),
    W*(hero?.41:.90)*1000/Math.max(800,bounds[1]-bounds[0]),H*.78*1000/Math.max(1700,bounds[3]-bounds[2]));
  const X=(hero?(mob?W*.50:W*.754):W*.5)-(bounds[0]+bounds[1])*scale/2000,Y=H*(hero?.83:.84)+Math.min(0,bounds[2])*scale/1000;
  function xy(j,off=0){return [X+off+j[0]*scale/1000,Y-j[1]*scale/1000]}
  function line(a,b){c.beginPath();c.moveTo(...a);c.lineTo(...b);c.stroke()}
  c.save();
  if(hero&&!mob){c.beginPath();c.rect(W*.505,0,W*.495,H);c.clip()}
  const w=hero?W*.32:W*.7, step=scale/4;
  c.lineWidth=.8;c.strokeStyle="#abc6b7";
  for(let i=-Math.ceil(w/step);i<=Math.ceil(w/step);i++){line([X+i*step-2.2*step,Y+step*.66],[X+i*step+2.2*step,Y-step*.66])}
  for(let i=-3;i<=3;i++)line([X-w,Y+i*step*.22],[X+w,Y+i*step*.22]);
  function pose(f,off,kind){
    const a=clip.joints[f];c.lineCap="round";c.lineJoin="round";c.setLineDash(kind===1?[5,4]:kind===2?[2,4]:[]);
    for(let j=1;j<a.length;j++){const left=(j>=10&&j<=15)||(j>=22&&j<=25),right=(j>=16&&j<=21)||j>=26;
      c.strokeStyle=kind===1?"#477cab":kind===2?"#b25d35":left?"#167e80":right?"#b65a31":"#20383e";
      c.lineWidth=kind?1.7:Math.max(2,scale*.022);line(xy(a[parents[j]],off),xy(a[j],off))}
    c.setLineDash([]);if(kind)return;
    a.forEach(point=>{c.beginPath();c.arc(...xy(point,off),Math.max(1.2,scale*.017),0,2*Math.PI);c.fillStyle="#f7faf1";c.fill();c.strokeStyle="#29484a";c.lineWidth=1;c.stroke()});
    if(hero||!overlays||el("contact").checked){clip.floor[f].forEach((point,i)=>{const p=xy(point,off),r=Math.max(2.7,scale*.028);c.save();c.translate(...p);if(i%2===0)c.rotate(Math.PI/4);c.fillStyle=clip.contact[f][i]?"#bd2164":"#ffffff";c.strokeStyle="#993b60";c.lineWidth=1;c.fillRect(-r,-r,r*2,r*2);c.strokeRect(-r,-r,r*2,r*2);c.restore()})}
    const q=xy(a[clip.focus],off);c.beginPath();c.arc(...q,Math.max(4,scale*.043),0,Math.PI*2);c.strokeStyle="#275596";c.lineWidth=1.6;c.stroke();
  }
  if(hero){pose(0,-scale*(mob?.94:1.0),1);pose(clip.joints.length-1,scale,2);pose(t,0,0)}
  else{if(overlays&&el("ghost").checked){pose(0,0,1);pose(clip.joints.length-1,0,2)}pose(t,0,0)}
  c.restore()
}
function redraw(){const raw=el("raw").checked;render(el("stage"),raw?{...take,...take.raw}:take,frame,false);render(el("hero-scene"),feature,heroFrame,true);slider.value=frame;el("clock").textContent=(frame/take.fps).toFixed(2)+" s";el("stage-mode").textContent="DDIM"+take.steps+(raw?" / RAW":" / FOOT LOCK + CORRECTION")}
function loop(now){if(!last)last=now;let n=Math.floor((now-last)/50);
  if(n){last+=50*n;if(playing)frame=(frame+n)%take.joints.length;if(!reduced.matches&&playing)heroFrame=(heroFrame+n)%feature.joints.length;if(playing)redraw()}
  requestAnimationFrame(loop)}
select.onchange=()=>choose(select.value);
el("play").onclick=()=>{setPlay(!playing);redraw()};slider.oninput=()=>{setPlay(false);frame=Number(slider.value);redraw()};
el("raw").onchange=el("corrected").onchange=el("ghost").onchange=el("contact").onchange=redraw;new ResizeObserver(redraw).observe(el("stage"));
window.addEventListener("resize",redraw);document.addEventListener("visibilitychange",()=>{last=0});
choose(take.id);setPlay(playing);if(reduced.matches){frame=Math.floor(take.joints.length/2);heroFrame=Math.floor(feature.joints.length/2);redraw()}requestAnimationFrame(loop);
