// 3D stage for the learning player: loads one avatar, plays any clip made for its rig, and draws only when something changes.
// It knows nothing about vocabulary or page layout.
import * as THREE from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {decode,frameAt} from './engine-math.mjs'

// Camera presets: angle around the avatar in degrees (0 = front), height angle, and the area that must stay visible in metres.
// Quarter and side views stand on the side of the signing hand.
export const VIEWS={front:{turn:0,rise:2},quarter:{turn:42,rise:5},side:{turn:88,rise:2}}
const TARGET=[0,0.91,0.05],AREA={width:0.74,height:0.98},FOV=24
const ZOOM={min:0.35,max:1.8}
const INSET={size:0.30,fov:16}                            // metres shown in the hand close-up

export async function getJson(url){
  const r=await fetch(url)
  if(!r.ok)throw Error(`${r.status} ${url}`)
  return r.json()
}

export function createStage(canvas,{onTime=()=>{},onEnd=()=>{},onView=()=>{}}={}){
  const calm=matchMedia('(prefers-reduced-motion: reduce)')
  const renderer=new THREE.WebGLRenderer({canvas,antialias:true,powerPreference:'low-power'})
  renderer.shadowMap.enabled=true
  renderer.shadowMap.type=THREE.PCFShadowMap
  renderer.autoClear=false
  const scene=new THREE.Scene()
  scene.background=new THREE.Color('#f3efe8')
  scene.add(new THREE.HemisphereLight('#fffaf3','#c9b8ad',2.0))
  const key=new THREE.DirectionalLight('#fff3e2',1.75)
  key.position.set(-1.0,2.6,2.6);key.target.position.set(0,0.9,0);key.castShadow=true
  key.shadow.mapSize.set(1024,1024);key.shadow.radius=4;key.shadow.intensity=0.55;key.shadow.bias=-0.0004;key.shadow.normalBias=0.008
  Object.assign(key.shadow.camera,{left:-0.6,right:0.6,top:0.7,bottom:-1.1,near:0.5,far:6})
  const fill=new THREE.DirectionalLight('#e6f0ff',0.55);fill.position.set(2.4,1.6,1.6)
  const rim=new THREE.DirectionalLight('#dff4ff',0.8);rim.position.set(1.6,2.2,-2.4)
  scene.add(key,key.target,fill,rim)
  const camera=new THREE.PerspectiveCamera(FOV,1,0.05,20),close=new THREE.PerspectiveCamera(INSET.fov,1,0.05,20)
  const controls=new OrbitControls(camera,canvas)
  Object.assign(controls,{enablePan:false,minPolarAngle:0.6,maxPolarAngle:1.75,enableDamping:!calm.matches,dampingFactor:0.12})

  const state={playing:false,time:0,speed:1,view:'front',hands:false,skeleton:false,clip:null}
  let model,skeleton,bones=new Map(),rest=new Map(),faces=new Map(),tracks=[],faceTracks=[]
  let width=0,height=0,fit=1,tween=null,pending=0,last=0,frames=0,disposed=false

  const distance=()=>fit*AREA.height/2/Math.tan(THREE.MathUtils.degToRad(FOV/2))
  function place(name){
    const v=VIEWS[name],side=state.clip?.hand==='left'?1:-1
    const phi=THREE.MathUtils.degToRad(90-v.rise),theta=THREE.MathUtils.degToRad(v.turn)*side
    return new THREE.Vector3().setFromSphericalCoords(distance(),phi,theta)
  }
  function view(name,instant=false){
    state.view=name;onView(name)
    const to=new THREE.Spherical().setFromVector3(place(name)),from=new THREE.Spherical().setFromVector3(camera.position.clone().sub(controls.target))
    to.theta=from.theta+Math.atan2(Math.sin(to.theta-from.theta),Math.cos(to.theta-from.theta))
    tween={from,to,start:performance.now(),length:instant||calm.matches?0:350}
    controls.target.set(...TARGET)
    invalidate()
  }
  function stepTween(now){
    const u=tween.length?Math.min((now-tween.start)/tween.length,1):1,e=u*u*(3-2*u),{from,to}=tween
    const mix=k=>from[k]+(to[k]-from[k])*e
    camera.position.setFromSphericalCoords(mix('radius'),mix('phi'),mix('theta')).add(controls.target)
    camera.lookAt(controls.target)
    if(u>=1)tween=null
  }
  function zoom(factor){
    const offset=camera.position.clone().sub(controls.target)
    offset.setLength(THREE.MathUtils.clamp(offset.length()*factor,controls.minDistance,controls.maxDistance))
    camera.position.copy(controls.target).add(offset)
    invalidate()
  }
  function turn(horizontal,vertical){
    const s=new THREE.Spherical().setFromVector3(camera.position.clone().sub(controls.target))
    s.theta+=THREE.MathUtils.degToRad(horizontal)
    s.phi=THREE.MathUtils.clamp(s.phi+THREE.MathUtils.degToRad(vertical),controls.minPolarAngle,controls.maxPolarAngle)
    camera.position.setFromSpherical(s).add(controls.target)
    state.view=null;onView(null);invalidate()
  }
  function resize(){
    const w=canvas.clientWidth,h=canvas.clientHeight
    if(!w||!h||(w===width&&h===height))return
    width=w;height=h
    renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(w,h,false)
    const before=distance()
    camera.aspect=w/h;camera.updateProjectionMatrix()
    fit=Math.max(1,AREA.width/AREA.height/camera.aspect)
    controls.minDistance=distance()*ZOOM.min;controls.maxDistance=distance()*ZOOM.max
    const offset=camera.position.clone().sub(controls.target)
    camera.position.copy(controls.target).add(offset.multiplyScalar(distance()/before))   // keep the user's angle and zoom
    invalidate()
  }

  function pose(t){
    const c=state.clip
    if(!c)return
    const {i,mix}=frameAt(c,t),a=new THREE.Quaternion(),b=new THREE.Quaternion()
    for(const {bone,values} of tracks){
      if(values.length===4){bone.quaternion.fromArray(values).normalize();continue}
      a.fromArray(values,i*4).normalize();b.fromArray(values,(i+1)*4).normalize()
      bone.quaternion.slerpQuaternions(a,b,mix)
    }
    for(const {targets,values} of faceTracks){
      const v=values[i]+(values[i+1]-values[i])*mix
      for(const [mesh,k] of targets)mesh.morphTargetInfluences[k]=v
    }
  }
  function aimClose(){
    const c=state.clip,sides=c?.hand==='left'?['L']:c?.hand==='both'?['L','R']:['R']
    const points=sides.map(s=>bones.get(`middle1.${s}`).getWorldPosition(new THREE.Vector3()))
    const centre=points.reduce((s,p)=>s.add(p),new THREE.Vector3()).divideScalar(points.length)
    const size=INSET.size+(points.length>1?points[0].distanceTo(points[1]):0)
    const d=size/2/Math.tan(THREE.MathUtils.degToRad(INSET.fov/2))
    close.position.copy(centre).add(camera.position.clone().sub(controls.target).setLength(d));close.lookAt(centre)
    close.near=d-size*0.55;close.far=d+3;close.updateProjectionMatrix()      // cut away what stands in front of the hand
  }
  // Close-up square in CSS pixels from the top right corner.
  const inset=()=>({side:Math.round(Math.min(width*0.36,height*0.40,260)),gap:12})
  function draw(){
    renderer.setScissorTest(false);renderer.setViewport(0,0,width,height);renderer.clear();renderer.render(scene,camera)
    if(state.hands&&model){
      aimClose()
      const {side,gap}=inset(),x=width-side-gap,y=height-side-gap
      renderer.setScissorTest(true);renderer.setScissor(x,y,side,side);renderer.setViewport(x,y,side,side)
      renderer.shadowMap.autoUpdate=false                 // same pose and light: reuse the shadow map
      renderer.clear();renderer.render(scene,close)
      renderer.shadowMap.autoUpdate=true
    }
    frames++
  }
  function tick(now){
    pending=0
    if(disposed)return
    const d=Math.min((now-last)/1000,0.25);last=now
    if(state.playing){
      state.time=Math.min(state.time+d*state.speed,state.clip.duration)
      pose(state.time);onTime(state.time)
      if(state.time>=state.clip.duration){state.playing=false;onEnd()}
    }
    if(tween)stepTween(now)
    const moving=controls.update()
    draw()
    if(state.playing||tween||moving)invalidate()
  }
  function invalidate(){if(!pending&&!disposed){if(!state.playing&&!tween)last=performance.now();pending=requestAnimationFrame(tick)}}
  controls.addEventListener('start',()=>{tween=null;if(state.view){state.view=null;onView(null)}})
  controls.addEventListener('change',invalidate)
  const watcher=new ResizeObserver(resize);watcher.observe(canvas)

  async function loadAvatar(url){
    const gltf=await new GLTFLoader().loadAsync(url)
    if(disposed)return
    model=gltf.scene
    bones=new Map();rest=new Map();faces=new Map()
    for(const [object,ref] of gltf.parser.associations)   // original node names, before Three.js removes the dots
      if(object.isBone)bones.set(gltf.parser.json.nodes[ref.nodes].name,object)
    for(const [name,b] of bones)rest.set(name,b.quaternion.clone())
    model.traverse(o=>{
      if(!o.isMesh)return
      o.frustumCulled=false;o.castShadow=o.receiveShadow=true
      for(const [name,k] of Object.entries(o.morphTargetDictionary??{}))faces.set(name,[...(faces.get(name)??[]),[o,k]])
    })
    scene.add(model)
    skeleton=new THREE.SkeletonHelper(model);skeleton.visible=state.skeleton
    skeleton.material.depthTest=false;skeleton.material.linewidth=2;scene.add(skeleton)
    view('front',true)
    return gltf.asset.extras
  }
  function setClip(clip,hand){
    const missing=Object.keys(clip.joints).filter(n=>!bones.has(n)).concat(Object.keys(clip.face).filter(n=>!faces.has(n)))
    if(missing.length)throw Error(`clip needs ${missing.join(', ')}`)
    for(const [name,b] of bones)b.quaternion.copy(rest.get(name))
    for(const list of faces.values())for(const [mesh,k] of list)mesh.morphTargetInfluences[k]=0
    tracks=Object.entries(clip.joints).map(([n,v])=>({bone:bones.get(n),values:decode(v)}))
    faceTracks=Object.entries(clip.face).map(([n,v])=>({targets:faces.get(n),values:decode(v)}))
    state.clip={fps:clip.fps,frames:clip.frames,duration:clip.duration,hand}
    seek(0)
  }
  function seek(t){if(state.clip){state.time=Math.min(Math.max(t,0),state.clip.duration);pose(state.time);onTime(state.time);invalidate()}}
  function play(){
    if(!state.clip||state.playing)return
    if(state.time>=state.clip.duration)state.time=0
    state.playing=true;last=performance.now();invalidate()
  }
  return {state,loadAvatar,setClip,seek,play,view,zoom,turn,inset,
    pause(){state.playing=false;invalidate()},
    set(name,value){state[name]=value;if(name==='skeleton'&&skeleton)skeleton.visible=value;invalidate()},
    probe(names){model.updateMatrixWorld(true);return {joints:Object.fromEntries(names.map(n=>[n,bones.get(n).getWorldPosition(new THREE.Vector3()).toArray()])),
      face:Object.fromEntries([...faces].map(([n,l])=>[n,l[0][0].morphTargetInfluences[l[0][1]]]))}},
    camera(){const c=new THREE.Spherical().setFromVector3(camera.position.clone().sub(controls.target));return {turn:THREE.MathUtils.radToDeg(c.theta),distance:c.radius}},
    stats(){const g=renderer.getContext(),e=g.getExtension('WEBGL_debug_renderer_info')
      const buffers=new Set();let morphs=0
      model?.traverse(o=>{const m=o.geometry;if(!m)return
        for(const a of [m.index,...Object.values(m.attributes),...Object.values(m.morphAttributes).flat()])if(a)buffers.add((a.data??a).array)
        morphs+=m.attributes.position.count*(m.morphAttributes.position?.length??0)*16})
      // Mesh data in memory, and the copy Three.js keeps of the face targets for the GPU (4 floats per vertex and target).
      const mesh_mb=+([...buffers].reduce((n,b)=>n+b.byteLength,0)/1048576).toFixed(2),face_texture_mb=+(morphs/1048576).toFixed(2)
      return {frames,mesh_mb,face_texture_mb,triangles:renderer.info.render.triangles,calls:renderer.info.render.calls,geometries:renderer.info.memory.geometries,textures:renderer.info.memory.textures,
        gpu:e?g.getParameter(e.UNMASKED_RENDERER_WEBGL):''}},
    // Time to draw one frame, including waiting for the GPU. For measurements only.
    measure(count=60){const g=renderer.getContext(),out=[],pixel=new Uint8Array(4),d=state.clip.duration
      for(let i=0;i<count;i++){const t=performance.now();pose(d*i/count);draw();g.readPixels(0,0,1,1,g.RGBA,g.UNSIGNED_BYTE,pixel);out.push(performance.now()-t)}
      pose(state.time);invalidate();return out.sort((a,b)=>a-b)},
    dispose(){disposed=true;cancelAnimationFrame(pending);watcher.disconnect();controls.dispose()
      scene.traverse(o=>{o.geometry?.dispose();o.skeleton?.dispose?.();for(const m of [o.material].flat())m?.dispose?.()})
      renderer.dispose()}}
}
