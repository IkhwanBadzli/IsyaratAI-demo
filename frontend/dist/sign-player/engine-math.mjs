// Clip decoding and timing, without any 3D code.
export function decode(text){
  const raw=atob(text),bytes=new Uint8Array(raw.length)
  for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i)
  const view=new DataView(bytes.buffer),out=new Float32Array(bytes.length/2)
  for(let i=0;i<out.length;i++)out[i]=view.getInt16(i*2,true)/32767
  return out
}

// Frame before `t` and the share of the way to the next one. The last frame sits exactly at the end of the clip.
export function frameAt(clip,t){
  const last=clip.frames-1,time=i=>Math.min(i/clip.fps,clip.duration)
  const i=Math.min(Math.max(Math.floor(t*clip.fps+1e-6),0),Math.max(last-1,0))
  const span=time(i+1)-time(i)
  return {i,mix:last?Math.min(Math.max((t-time(i))/span,0),1):0}
}
