(() => {
  const endpoint = window.POCKETTAKE_LIVE?.endpoint?.trim();
  if (!endpoint) return;
  let url;
  try {url=new URL(endpoint,location.href);if(url.protocol!=="https:"||url.username||url.password)return;}catch{return;}
  const prompt=el("live-prompt"), submit=el("live-generate"), play=el("live-play"), time=el("live-time"), msg=el("live-msg");
  let motion=null, at=0, tick=0, raf=0, running=false;
  prompt.disabled=false;submit.disabled=false;el("live-status").textContent="READY";
  el("live-empty").firstElementChild.textContent="Live stage";el("live-empty").lastElementChild.textContent="Waiting for a direction.";msg.textContent="";
  const draw=()=>{if(!motion)return;render(el("live-canvas"),motion,at,false,false);time.value=at;el("live-clock").textContent=(at/motion.fps).toFixed(2)+" s";};
  function animate(now){if(!running)return;if(!tick)tick=now;let n=Math.floor((now-tick)*motion.fps/1000);if(n){tick+=n*1000/motion.fps;at=(at+n)%motion.joints.length;draw()}raf=requestAnimationFrame(animate)}
  function playback(v){cancelAnimationFrame(raf);running=v;tick=0;play.firstElementChild.src="assets/"+(v?"pause":"play")+".svg";play.ariaLabel=v?"Pause live result":"Play live result";if(v)raf=requestAnimationFrame(animate)}
  play.onclick=()=>playback(!running);time.oninput=()=>{playback(false);at=Number(time.value);draw()};
  new ResizeObserver(draw).observe(el("live-canvas"));
  function check(x){
    const pt=p=>Array.isArray(p)&&p.length===2&&p.every(v=>Number.isFinite(v)&&Math.abs(v)<=100000);
    const n=x?.joints?.length;
    if(!Number.isInteger(n)||n<2||n>300||!(x.fps>=1&&x.fps<=60)||!Number.isFinite(x.fps)||
      !x.joints.every(f=>Array.isArray(f)&&f.length===30&&f.every(pt))||
      x.floor?.length!==n||!x.floor.every(f=>Array.isArray(f)&&f.length===4&&f.every(pt))||
      x.contact?.length!==n||!x.contact.every(f=>Array.isArray(f)&&f.length===4&&f.every(v=>v===0||v===1)))throw Error("Unexpected motion format.");
    const pts=x.joints.flat(),xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]);
    return {...x,focus:0,bounds:[Math.min(...xs),Math.max(...xs),Math.min(0,...ys),Math.max(...ys)]};
  }
  el("live-form").onsubmit=async ev=>{
    ev.preventDefault();if(!prompt.value.trim()||submit.disabled)return;submit.disabled=true;
    msg.textContent="Generating…";const ctrl=new AbortController(), timer=setTimeout(()=>ctrl.abort(),90000);
    try{
      const r=await fetch(url,{method:"POST",credentials:"omit",headers:{"Content-Type":"application/json"},body:JSON.stringify({text:prompt.value.trim(),fps:20,steps:16}),signal:ctrl.signal});
      if(!r.ok)throw Error("Server unavailable.");const next=check(await r.json());
      playback(false);motion=next;at=0;time.max=motion.joints.length-1;time.disabled=play.disabled=false;el("live-empty").hidden=true;
      msg.textContent="Generated result";draw();playback(!reduced.matches);
    }catch(e){msg.textContent=e.name==="AbortError"?"Request timed out.":("Could not generate motion. "+e.message)}
    finally{clearTimeout(timer);submit.disabled=false}
  };
})();
