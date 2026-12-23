// Page logic for the learning player. Everything about a sign comes from manifest.json; add ?dev=1 for diagnostics.
// ?embed=1&lang=ms shows only the player, for a frame in another page of the same origin, which can call window.playerPage.
// The frame tells that page when a sign was played to its end. &quiz=1 hides every text that would name or describe the sign.
import {TEXT} from './text.mjs'

const $=s=>document.querySelector(s),all=s=>[...document.querySelectorAll(s)]
const params=new URLSearchParams(location.search),dev=params.has('dev'),embed=params.has('embed'),quiz=params.has('quiz'),base='learn/'
const remember=(k,v)=>{try{if(v===undefined)return localStorage.getItem(k);localStorage.setItem(k,v)}catch{return null}}
let lang=(params.get('lang')??remember('isyarat.language'))==='en'?'en':'ms',manifest=null,clip=null,stage=null,engine=null,ticket=0,problem=null,view='front',shown={},loop=false
const cache=new Map(),t=k=>TEXT[lang][k],label=c=>lang==='ms'?c.label_ms:c.label_en,cap=s=>s[0].toUpperCase()+s.slice(1)
const KEEP=12                                             // clips in memory, so that a long lesson does not fill a phone
async function get(url,as='json'){const r=await fetch(url);if(!r.ok)throw Error(`${r.status} ${url}`);return r[as]()}
/** One clip, fetched once. The oldest one is forgotten when there are too many. */
function clipData(c){
  if(!cache.has(c.file)){
    const p=get(base+c.file);p.catch(()=>cache.delete(c.file));cache.set(c.file,p)
    if(cache.size>KEEP)cache.delete(cache.keys().next().value)
  }
  return cache.get(c.file)
}
const PLAY='M8 5v14l11-7z',PAUSE='M7 5h4v14H7zM14 5h4v14h-4z'

const phaseAt=time=>clip?.phases.findLast?.(p=>p.t<=time+1e-3)??clip?.phases[0]
// The caption names the step being approached, so it changes when the movement towards it begins.
const towards=time=>clip?.phases.find(p=>p.t>=time-1e-3)??phaseAt(time)

function showTime(time){
  $('#time').value=time;$('#time').style.setProperty('--done',`${clip?time/clip.duration*100:0}%`)
  $('#clock').textContent=`${time.toFixed(1)} / ${(clip?.duration??0).toFixed(1)} s`
  $('#time').setAttribute('aria-valuetext',$('#clock').textContent)
  const phase=clip&&towards(time),text=phase&&!quiz?cap(phase[lang]):''
  if(phase!==shown.phase||text!==shown.text||!time){       // the rest of the page changes only when the step changes
    shown={phase,text};$('#phase').textContent=text
    all('#steps li').forEach((li,i)=>li.classList.toggle('now',clip.phases[i]===phase))
    if(dev&&stage)$('#stats').textContent=JSON.stringify(stage.stats(),null,1)
  }
}
function showPlaying(){
  const on=!!stage?.state.playing
  $('#play path').setAttribute('d',on?PAUSE:PLAY);$('#play span').textContent=t(on?'pause':'play')
}
function showView(v){view=v;all('[data-view]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.view===v));showHint()}
function showHint(){
  const s=clip?.suggested_views[0]
  $('#hint').hidden=!s
  if(!s)return
  $('#reason').textContent=lang==='ms'?s.reason_ms:s.reason_en
  $('#use').textContent=t('suggest')(t(s.view));$('#use').hidden=view===s.view
}
function showMessage(){
  const box=$('#message');box.replaceChildren();box.hidden=!problem
  if(!problem)return
  box.append(Object.assign(document.createElement('p'),{textContent:t(problem)}))
  if(problem==='failed')box.append(Object.assign(document.createElement('button'),{textContent:t('retry'),className:'main',onclick:()=>location.reload()}))
}
function translate(){
  document.documentElement.lang=lang;document.title=`${t('title')} · IsyaratAI`
  all('[data-text]').forEach(e=>{e.textContent=t(e.dataset.text)})
  all('[data-label]').forEach(e=>{e.setAttribute('aria-label',t(e.dataset.label));if(e.classList.contains('icon'))e.title=t(e.dataset.label)})
  all('[data-lang]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.lang===lang))
  showFull();showPlaying();showMessage()
  if(!manifest)return
  $('.clips').replaceChildren(...manifest.clips.map(c=>{
    const b=Object.assign(document.createElement('button'),{textContent:cap(label(c)),onclick:()=>{location.hash=c.id}})
    b.setAttribute('aria-pressed',c===clip);return b}))
  if(!clip)return
  $('#name').textContent=cap(label(clip));$('#status').textContent=t('status')[clip.review_status]
  $('#status').dataset.status=clip.review_status
  $('#badge').textContent=t('badge')[clip.review_status]??'';$('#badge').hidden=!$('#badge').textContent
  $('canvas').setAttribute('aria-label',quiz?t('unnamed'):`${t('avatar')(label(clip))}. ${t('status')[clip.review_status]}`)
  $('#reference').hidden=!clip.reference;$('#reference').textContent=t('reference')
  if(clip.reference)$('#reference').href=clip.reference
  $('#steps').replaceChildren(...clip.phases.map(p=>{
    const li=document.createElement('li'),b=Object.assign(document.createElement('button'),{className:'link',textContent:cap(p[lang]),onclick:()=>{stage?.pause();showPlaying();stage?.seek(p.t)}})
    li.append(b);return li}))
  shown={};showHint();showTime(stage?.state.time??0)
}

async function select(id){
  const next=manifest.clips.find(c=>c.id===id)??manifest.clips[0],mine=++ticket
  if(!next){problem='empty';return translate()}
  if(next===clip&&stage?.state.clip)return
  stage?.pause();clip=next
  $('#time').max=clip.duration
  $('#marks').replaceChildren(...clip.phases.map(p=>{const i=document.createElement('i');i.style.left=`${p.t/clip.duration*100}%`;return i}))
  translate()
  try{
    const data=await clipData(next)
    if(mine!==ticket)return                               // another sign was chosen while this one was loading
    if(data.rig!==manifest.avatar.rig||data.rig_version!==manifest.avatar.rig_version)throw Error('clip and avatar use different rigs')
    stage.setClip(data,next.hand);problem=null;showMessage()
    if(view)stage.view(view,true)
    if(!matchMedia('(prefers-reduced-motion: reduce)').matches)stage.play()
    showPlaying()
  }catch(e){if(mine===ticket)fail(e)}
}
function fail(e){console.error(e);problem='failed';stage?.pause();showPlaying();showMessage()}

const box=$('.player')
const isFull=()=>document.fullscreenElement===box||box.classList.contains('fill')
function showFull(){const b=$('#full'),k=t(isFull()?'exitFull':'full');b.setAttribute('aria-label',k);b.title=k;b.setAttribute('aria-pressed',isFull())}
async function toggleFull(){
  if(document.fullscreenElement)await document.exitFullscreen()
  else if(box.classList.contains('fill'))box.classList.remove('fill')
  else try{await box.requestFullscreen()}catch{box.classList.add('fill')}   // iPhone Safari has no element full screen: fill the page
  document.body.classList.toggle('locked',box.classList.contains('fill'));showFull()
}
// Playing through at any speed counts; dragging the timeline to the end does not, because the engine is then paused.
function ended(){
  showPlaying();if(embed&&parent!==window&&clip)parent.postMessage({type:'sign-played',id:clip.id},location.origin)
  const over=clip;if(loop)setTimeout(()=>{if(loop&&clip===over&&!stage.state.playing&&stage.state.time>=clip.duration){stage.play();showPlaying()}},400)
}
// One step at a time, without playing. Steps are the moments that the timeline marks.
function step(by){
  if(!stage?.state.clip)return
  stage.pause();showPlaying()
  const now=stage.state.time,to=by>0?clip.phases.find(p=>p.t>now+.02):clip.phases.findLast(p=>p.t<now-.02)
  stage.seek(to?.t??(by>0?clip.duration:0))
}
function toggle(name){
  const on=!stage.state[name];stage.set(name,on);$('#'+name).setAttribute('aria-pressed',on)
  if(name==='hands')placeInset()
}
function placeInset(){
  const el=$('#inset');el.hidden=!stage?.state.hands
  if(!el.hidden){const {side,gap}=stage.inset();Object.assign(el.style,{width:side+'px',height:side+'px',top:gap+'px',right:gap+'px'})}
}
function playPause(){if(stage?.state.clip){stage.state.playing?stage.pause():stage.play();showPlaying()}}

$('#play').onclick=playPause
$('#replay').onclick=()=>{if(stage?.state.clip){stage.pause();stage.seek(0);stage.play();showPlaying()}}
function setLoop(on){loop=on;$('#loop').setAttribute('aria-pressed',on)}
$('#loop').onclick=()=>{setLoop(!loop);remember('isyarat.loop',loop?'yes':'no');if(loop&&stage?.state.clip&&stage.state.time>=clip.duration){stage.play();showPlaying()}}
$('#back').onclick=()=>step(-1);$('#ahead').onclick=()=>step(1)
$('#time').oninput=e=>{stage?.pause();showPlaying();stage?.seek(+e.target.value)}
// Speed and repetition are choices of the learner, so they stay for the next sign and the next visit.
const speeds=all('[data-speed]')
let speed=1
function setSpeed(v){speed=v;stage?.set('speed',v);speeds.forEach(o=>o.setAttribute('aria-pressed',+o.dataset.speed===v))}
speeds.forEach(b=>{b.onclick=()=>{setSpeed(+b.dataset.speed);remember('isyarat.speed',b.dataset.speed)}})
setSpeed(+(speeds.find(b=>b.dataset.speed===remember('isyarat.speed'))??{dataset:{speed:1}}).dataset.speed)
setLoop(remember('isyarat.loop')==='yes')
$('#more').onclick=()=>{const on=$('.controls').classList.toggle('open');$('#more').setAttribute('aria-expanded',on)}
all('[data-view]').forEach(b=>{b.onclick=()=>stage?.view(b.dataset.view)})
$('#use').onclick=()=>{stage?.view(clip.suggested_views[0].view);$('#views [aria-pressed=true]').focus()}
$('#in').onclick=()=>stage?.zoom(1/1.2);$('#out').onclick=()=>stage?.zoom(1.2)
$('#hands').onclick=()=>stage&&toggle('hands')
$('#skeleton').onclick=()=>stage&&toggle('skeleton')
$('#full').onclick=toggleFull
document.addEventListener('fullscreenchange',showFull)
all('[data-lang]').forEach(b=>{b.onclick=()=>{lang=b.dataset.lang;remember('isyarat.language',lang);translate()}})
$('canvas').onkeydown=e=>{const s={ArrowLeft:[-12,0],ArrowRight:[12,0],ArrowUp:[0,-6],ArrowDown:[0,6]}[e.key];if(s){e.preventDefault();stage?.turn(...s)}}
addEventListener('keydown',e=>{
  if(e.key===' '&&!e.target.closest('button,a')){e.preventDefault();playPause()}
  if(e.key==='Escape'&&box.classList.contains('fill'))toggleFull()
})
addEventListener('hashchange',()=>manifest&&engine&&select(location.hash.slice(1)))
document.addEventListener('visibilitychange',()=>{if(document.hidden&&stage?.state.playing){stage.pause();showPlaying()}})

$('#skeleton').hidden=$('#stats').hidden=!dev
document.body.classList.toggle('embed',embed)
if(embed)window.playerPage={
  language(l){lang=l==='en'?'en':'ms';translate()},
  choose(id){location.replace(location.href.split('#')[0]+'#'+id)},   // full address: '#id' would mean the calling page
  prepare(id){const c=manifest?.clips.find(c=>c.id===id);if(c)clipData(c).catch(()=>{})},   // the next clip of a lesson, and only that one
  show({time,view:v,hands}){
    if(!stage?.state.clip)return
    stage.pause();showPlaying();stage.seek(time)
    if(v)stage.view(v)
    if(hands!==undefined&&hands!==stage.state.hands)toggle('hands')
  }}
problem='loading';translate();showView('front')
try{
  performance.mark('start')
  // The 3D code, the avatar and the first clip arrive side by side. The page is readable before that.
  let avatar
  const list=get(base+'manifest.json').then(m=>{
    if(!dev)m.clips=m.clips.filter(c=>c.kind==='sign')
    avatar=get(base+m.avatar.file,'arrayBuffer');avatar.catch(()=>{})
    const first=m.clips.find(c=>c.id===location.hash.slice(1))??m.clips[0]
    if(first)clipData(first).catch(()=>{})
    return m})
  ;[engine,manifest]=await Promise.all([import('./engine.mjs'),list])
  translate()
  try{stage=engine.createStage($('canvas'),{onTime:showTime,onEnd:ended,onView:showView})}
  catch(e){problem='noWebgl';showMessage();throw Object.assign(e,{shown:true})}
  new ResizeObserver(placeInset).observe($('.stage'))
  stage.set('speed',speed)
  await stage.loadAvatar(await avatar)
  await select(location.hash.slice(1))
  performance.measure('ready','start')
  if(dev||embed)window.player=stage                              // for diagnostics and tests
  document.body.dataset.ready='yes'
}catch(e){if(!e.shown)fail(e);else console.error(e)}
