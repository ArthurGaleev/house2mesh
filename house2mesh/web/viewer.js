import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {attachRotationRings,syncOrbitFrame,preserveOrbitVertical} from './rotation-controls.js';
import {attachFirstPerson} from './first-person-controls.js';

const $=id=>document.getElementById(id),viewport=$('viewport'),message=$('message');
const renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setClearColor(0xe9eef0);
renderer.outputColorSpace=THREE.SRGBColorSpace;viewport.prepend(renderer.domElement);
renderer.domElement.tabIndex=0;renderer.domElement.setAttribute('aria-label','Mesh: drag to orbit, Shift-drag to pan, scroll to zoom');
const scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera(43,1,.001,10000);
const controls=new OrbitControls(camera,renderer.domElement);
controls.enableDamping=true;controls.dampingFactor=.12;controls.zoomToCursor=true;
controls.screenSpacePanning=true;
controls.minPolarAngle=.00001;controls.maxPolarAngle=Math.PI-.00001;
scene.add(new THREE.HemisphereLight(0xffffff,0x617985,1.5));
const key=new THREE.DirectionalLight(0xffffff,1.8);key.position.set(4,6,5);scene.add(key);
const fill=new THREE.DirectionalLight(0xffffff,.6);fill.position.set(-4,1,-3);scene.add(fill);
const colourMaterial=new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.DoubleSide});
const greyMaterial=new THREE.MeshStandardMaterial({color:0xa6bdc8,roughness:.9,metalness:0,side:THREE.DoubleSide,flatShading:true});
let experiments=[],active=null,model=null,positions=null,radius=1,center=new THREE.Vector3(),dirty=true;
let request=0,controller=null;
const navigationUp=new THREE.Vector3(0,1,0),navigationFront=new THREE.Vector3(0,0,1);
preserveOrbitVertical(controls,navigationUp);
let manualUp=false,ringsVisible=false,fullscreenFallback=false,previousToolsHidden=false;
const savedViews=new Map(),selectedComponents=new Map();
const storageKey='house2mesh.viewer.v1';
try{const saved=JSON.parse(localStorage.getItem(storageKey)||'{}');for(const [k,v] of Object.entries(saved.views||{}))savedViews.set(k,v);for(const [k,v] of Object.entries(saved.components||{}))selectedComponents.set(k,v);}catch{}
const invalidate=()=>{dirty=true;};
const rings=attachRotationRings({camera,controls,canvas:renderer.domElement,container:viewport,
  enabled:()=>!!model&&ringsVisible&&!firstPerson.active,
  frame:navigationFrame,
  invalidate,onEnd:rememberView});
// Deliberately hidden on every new page load; this preference isn't inherited.
$('rings').setAttribute('aria-pressed','false');
const firstPerson=attachFirstPerson({camera,controls,canvas:renderer.domElement,vertical:navigationUp,
  radius:()=>radius,syncOrbit:()=>syncOrbitFrame(controls),invalidate,onEnd:rememberView,
  onExit:()=>setNavigationMode('orbit'),onCaptureChange:updateNavigationHelp});
function updateNavigationHelp(){
  const walking=firstPerson.active,look=firstPerson.locked?'Move mouse to look':
    firstPerson.capturePending?'Capturing mouse…':'Move mouse over mesh to look (capture unavailable; window edges limit turning)';
  $('navigation-help').textContent=walking?`${look} · WASD / arrows to move · Q/E for height · Shift for faster movement · Shift+F fullscreen · Esc for orbit`:
    'Drag to orbit · Shift/right-drag to pan · scroll to zoom · double-click a surface to set the pivot · F to fit · Shift+F fullscreen';
  renderer.domElement.setAttribute('aria-label',walking?`Mesh: first person; ${look}; WASD or arrow keys to move; Q/E for height; Shift+F for fullscreen; Escape to exit`:'Mesh: drag to orbit, Shift-drag to pan, scroll to zoom; Shift+F for fullscreen');
}
function setNavigationMode(mode){
  rings.cancel();firstPerson.setActive(mode==='first-person'&&!!model);
  const walking=firstPerson.active;
  $('mode-orbit').setAttribute('aria-pressed',String(!walking));
  $('mode-first-person').setAttribute('aria-pressed',String(walking));
  for(const id of ['rings','roll','set-up','reset-up'])$(id).disabled=walking;
  updateNavigationHelp();
  if(walking)$('notice').textContent='Free movement through surfaces; no collision or floor constraint.';
  else $('notice').textContent='Viewpoints are remembered separately for each mesh.';
  invalidate();
}
$('mode-orbit').onclick=()=>setNavigationMode('orbit');
$('mode-first-person').onclick=()=>setNavigationMode('first-person');

function updateOrientationNote(){
  $('orientation-note').textContent=manualUp?'Vertical: chosen in this viewer; not measured gravity.':active?.item.upright?.up?`Vertical: ${active.item.upright.source}.`:'Vertical: camera axes; gravity unknown.';
}
function resetNavigationFrame(){
  const upright=active?.item.upright;
  navigationUp.fromArray(upright?.up||[0,1,0]).normalize();
  navigationFront.fromArray(upright?.front||[0,0,1]).normalize();
  manualUp=false;updateOrientationNote();
}
function navigationFrame(){
  const front=navigationFront.clone().addScaledVector(navigationUp,-navigationFront.dot(navigationUp));
  if(front.lengthSq()<1e-10)front.set(0,0,1).applyQuaternion(new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0,1,0),navigationUp));
  front.normalize();
  const right=new THREE.Vector3().crossVectors(navigationUp,front).normalize();
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(right,navigationUp,front));
}

function rememberView(){
  if(!active||!model)return;
  savedViews.set(active.key,{eye:camera.position.toArray(),up:camera.up.toArray(),target:controls.target.toArray(),navigationUp:navigationUp.toArray(),navigationFront:navigationFront.toArray(),manualUp});
  try{localStorage.setItem(storageKey,JSON.stringify({views:Object.fromEntries([...savedViews].slice(-100)),components:Object.fromEntries(selectedComponents)}));}catch{}
}
function restoreView(value){
  if(!value||!['eye','up','target'].every(k=>Array.isArray(value[k])&&value[k].length===3&&value[k].every(n=>Number.isFinite(n)&&Math.abs(n)<1e8)))return false;
  if(Math.hypot(...value.up)<1e-8)return false;
  camera.position.fromArray(value.eye);camera.up.fromArray(value.up);controls.target.fromArray(value.target);
  if(camera.position.distanceTo(controls.target)<1e-8)return false;
  if(Array.isArray(value.navigationUp)&&value.navigationUp.length===3&&value.navigationUp.every(Number.isFinite)&&Math.hypot(...value.navigationUp)>1e-8){
    navigationUp.fromArray(value.navigationUp).normalize();manualUp=value.manualUp===true;
  }
  if(Array.isArray(value.navigationFront)&&value.navigationFront.length===3&&value.navigationFront.every(Number.isFinite)&&Math.hypot(...value.navigationFront)>1e-8)navigationFront.fromArray(value.navigationFront).normalize();
  updateOrientationNote();
  syncOrbitFrame(controls);controls.update();return true;
}
function fit(name='fit'){
  if(!model)return;
  setNavigationMode('orbit');
  rings.cancel();
  const directions={fit:[1,Math.SQRT2,1],front:[0,0,1],side:[1,0,0],top:[0,1,.001]};
  const direction=new THREE.Vector3(...(directions[name]||directions.fit)).applyQuaternion(navigationFrame());
  camera.up.copy(navigationUp);
  const vfov=THREE.MathUtils.degToRad(camera.fov),hfov=2*Math.atan(Math.tan(vfov/2)*camera.aspect);
  const distance=radius/Math.sin(Math.min(vfov,hfov)/2)*1.12;
  camera.position.copy(center).addScaledVector(direction.normalize(),distance);
  controls.target.copy(center);syncOrbitFrame(controls);controls.update();invalidate();rememberView();
}
function dispose(object){
  if(!object)return;scene.remove(object);
  object.traverse(o=>{o.geometry?.dispose();for(const m of Array.isArray(o.material)?o.material:o.material?[o.material]:[]){if(m!==greyMaterial&&m!==colourMaterial){for(const v of Object.values(m))if(v?.isTexture)v.dispose();m.dispose();}}});
}
function applyAppearance(){
  if(model)model.traverse(o=>{if(o.isMesh)o.material=$('colour').checked&&o.geometry.attributes.color?colourMaterial:greyMaterial;});
  if(positions)positions.visible=$('cameras').checked;
  greyMaterial.wireframe=colourMaterial.wireframe=$('wire').checked;
  if(active)$('download').href=$('colour').checked&&active.item.colour_asset?active.item.colour_asset:active.item.asset;
  invalidate();
}
function showStats(experiment,item){
  const f=n=>Number(n||0).toLocaleString();
  const seconds=experiment.seconds;
  $('state').textContent=experiment.quality==='globally_distorted'?'Global distortion':experiment.status==='partial'?'Partial result':experiment.status;
  $('state').classList.toggle('caution',experiment.quality==='globally_distorted'||experiment.status==='partial'||experiment.status==='failed');
  $('stats').textContent=`${f(experiment.inputs)} input photos · ${f(experiment.camera_count)} ${experiment.camera_kind} cameras · ${experiment.items.length} mesh${experiment.items.length===1?'':'es'} · ${String(experiment.device).toUpperCase()}${Number.isFinite(seconds)?` · ${(seconds/60).toFixed(1)} min`:''}`;
  $('result-note').textContent=experiment.note+(item?` Showing ${f(item.camera_count)} cameras / ${f(item.triangles)} triangles.`:'');
  $('view-label').textContent=`${experiment.title} · ${item?.name||'No mesh'} · ${$('state').textContent}`;
}
function updateURL(experiment,item){
  const params=new URLSearchParams({experiment:experiment.id});if(item)params.set('component',item.id);
  history.replaceState(null,'','#'+params.toString());
}
async function loadSelection(experiment,item){
  showStats(experiment,item);updateURL(experiment,item);
  const key=item?`${experiment.id}/${item.id}/${item.identity}`:null;
  if(active?.key===key&&model){active={experiment,item,key};return;}
  setNavigationMode('orbit');rememberView();rings.cancel();controller?.abort();controller=new AbortController();
  const signal=controller.signal,token=++request;
  active=null;dispose(model);dispose(positions);model=positions=null;
  $('download').removeAttribute('href');$('save').disabled=true;$('mode-first-person').disabled=true;message.hidden=false;
  message.textContent=item?'Loading mesh…':'No saved mesh is available for this run yet.';invalidate();
  if(!item)return;
  try{
    const url=item.colour_asset||item.asset;
    const response=await fetch(url,{signal});if(!response.ok)throw new Error(`Mesh could not be loaded (${response.status}).`);
    const gltf=await new GLTFLoader().parseAsync(await response.arrayBuffer(),new URL('.',new URL(url,location.href)).href);
    if(token!==request){dispose(gltf.scene);return;}
    model=gltf.scene;
    model.traverse(o=>{if(o.isMesh){for(const m of Array.isArray(o.material)?o.material:[o.material]){for(const v of Object.values(m))if(v?.isTexture)v.dispose();m.dispose();}o.material=greyMaterial;if(!o.geometry.attributes.normal)o.geometry.computeVertexNormals();}});
    scene.add(model);const box=new THREE.Box3().setFromObject(model);box.getCenter(center);radius=box.getSize(new THREE.Vector3()).length()/2||1;
    camera.near=Math.max(radius*.0001,1e-6);camera.far=Math.max(radius*200,10);camera.updateProjectionMatrix();
    controls.minDistance=radius*.002;controls.maxDistance=radius*150;
    active={experiment,item,key};selectedComponents.set(experiment.id,item.id);
    resetNavigationFrame();
    if(!restoreView(savedViews.get(key)))fit();
    applyAppearance();message.hidden=true;$('save').disabled=false;$('mode-first-person').disabled=false;
    $('notice').textContent='Viewpoints are remembered separately for each mesh.';
    if(item.cameras){
      try{
        const response=await fetch(item.cameras,{signal});if(!response.ok)throw new Error('missing cameras');
        const data=await response.json();if(token!==request)return;
        const coords=[];for(const c of data.cameras||[]){const m=c.world_from_camera;const p=m?.length===4?[m[0][3],m[1][3],m[2][3]]:[];if(p.length===3&&p.every(Number.isFinite))coords.push(...p);}
        const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(coords,3));
        positions=new THREE.Points(geometry,new THREE.PointsMaterial({color:0xc94d3d,size:4,sizeAttenuation:false,depthTest:false,depthWrite:false}));
        positions.renderOrder=10;
        scene.add(positions);applyAppearance();
      }catch(error){if(token===request&&error.name!=='AbortError')$('notice').textContent='Mesh loaded; camera overlay is unavailable.';}
    }
    rememberView();
  }catch(error){if(token===request&&error.name!=='AbortError'){message.textContent=String(error.message||error);message.hidden=false;}}
}
function chooseExperiment(id,component){
  const experiment=experiments.find(x=>x.id===id);if(!experiment)return;
  $('experiment').value=id;$('component').replaceChildren();
  for(const item of experiment.items){const option=new Option(`${item.name} · ${item.camera_count} photos · ${Number(item.triangles).toLocaleString()} triangles`,item.id);$('component').add(option);}
  const wanted=component??selectedComponents.get(id);
  const item=experiment.items.find(x=>x.id===wanted)||experiment.items[0];
  $('component').disabled=experiment.items.length<2;
  if(item)$('component').value=item.id;
  return loadSelection(experiment,item);
}
async function refresh(){
  $('refresh').disabled=true;
  try{
    const response=await fetch('/api/experiments',{cache:'no-store'});if(!response.ok)throw new Error('Could not read saved experiments.');
    const data=await response.json();experiments=data.experiments;
    const params=new URLSearchParams(location.hash.slice(1)),id=active?.experiment.id||params.get('experiment');
    $('experiment').replaceChildren();for(const experiment of experiments)$('experiment').add(new Option(`${experiment.title} — ${experiment.id}`,experiment.id));
    if(!experiments.length){
      setNavigationMode('orbit');rememberView();rings.cancel();controller?.abort();request++;
      dispose(model);dispose(positions);model=positions=active=null;
      $('component').replaceChildren();$('component').disabled=true;
      $('download').removeAttribute('href');$('save').disabled=true;
      $('mode-first-person').disabled=true;
      $('stats').textContent=$('result-note').textContent='';
      message.hidden=false;message.textContent='No saved experiments yet. Results will appear here after reconstruction.';
      $('state').textContent='No results';$('state').classList.remove('caution');invalidate();return;
    }
    await chooseExperiment(experiments.find(x=>x.id===id)?.id||experiments[0].id,active?.item.id||params.get('component'));
  }catch(error){$('notice').textContent=error.message;}
  finally{$('refresh').disabled=false;}
}
$('experiment').addEventListener('change',()=>chooseExperiment($('experiment').value));
$('component').addEventListener('change',()=>chooseExperiment($('experiment').value,$('component').value));
$('refresh').onclick=refresh;$('fit').onclick=()=>fit();
for(const button of document.querySelectorAll('[data-view]'))button.onclick=()=>fit(button.dataset.view);
$('roll').onclick=()=>{if(!model)return;rings.cancel();camera.up.applyAxisAngle(camera.getWorldDirection(new THREE.Vector3()),Math.PI/2);syncOrbitFrame(controls);controls.update();invalidate();rememberView();};
$('set-up').onclick=()=>{
  if(!model)return;rings.cancel();camera.updateMatrixWorld();
  navigationUp.set(0,1,0).applyQuaternion(camera.quaternion).normalize();
  navigationFront.copy(camera.position).sub(controls.target).normalize();
  manualUp=true;camera.up.copy(navigationUp);syncOrbitFrame(controls);controls.update();
  updateOrientationNote();invalidate();rememberView();
  $('notice').textContent='Upright and front directions saved for this mesh. Fit uses a 45° overview; geometry is unchanged.';
};
$('reset-up').onclick=()=>{
  if(!model)return;resetNavigationFrame();fit();
  $('notice').textContent='Restored the exported viewing frame.';
};
for(const id of ['colour','wire','cameras'])$(id).onchange=applyAppearance;
$('rings').onclick=()=>{
  ringsVisible=!ringsVisible;rings.cancel();invalidate();
  $('rings').setAttribute('aria-pressed',String(ringsVisible));
  const label=ringsVisible?'Hide rotation rings':'Show rotation rings';
  $('rings').setAttribute('aria-label',label);$('rings').title=label;
};
function syncDisplayButtons(){
  const full=!!document.fullscreenElement||fullscreenFallback;
  const hidden=document.body.classList.contains('tools-hidden')||!!document.fullscreenElement;
  $('toggle-tools').setAttribute('aria-expanded',String(!hidden));
  $('toggle-tools').setAttribute('aria-label',hidden?'Show controls':'Hide controls');
  $('toggle-tools').title=hidden?'Show controls':'Hide controls · Esc restores them';
  $('fullscreen').setAttribute('aria-pressed',String(full));
  const label=full?(fullscreenFallback?'Exit expanded view':'Exit fullscreen'):'Enter fullscreen';
  $('fullscreen').setAttribute('aria-label',label);$('fullscreen').title=label+' · Shift+F';
}
function showTools(show){document.body.classList.toggle('tools-hidden',!show);syncDisplayButtons();}
async function exitFullscreen(){
  if(document.fullscreenElement)await document.exitFullscreen();
  if(fullscreenFallback){fullscreenFallback=false;showTools(!previousToolsHidden);}
  syncDisplayButtons();
}
$('toggle-tools').onclick=async()=>{
  if(document.fullscreenElement||fullscreenFallback){await exitFullscreen();showTools(true);}
  else showTools(document.body.classList.contains('tools-hidden'));
};
async function toggleFullscreen(){
  rings.cancel();
  if(document.fullscreenElement||fullscreenFallback)return exitFullscreen();
  previousToolsHidden=document.body.classList.contains('tools-hidden');
  try{
    if(!viewport.requestFullscreen)throw new Error('Fullscreen unavailable');
    await viewport.requestFullscreen();
  }catch{
    // Embedded browsers may not expose native fullscreen. Still fill their
    // entire page, with the same exit button and Escape behavior.
    fullscreenFallback=true;showTools(false);
  }
  syncDisplayButtons();
}
$('fullscreen').onclick=toggleFullscreen;
document.addEventListener('fullscreenchange',syncDisplayButtons);
document.addEventListener('keydown',event=>{
  if(event.key==='Escape'){rings.cancel();if(fullscreenFallback)exitFullscreen();else if(!document.fullscreenElement)showTools(true);}
  if(event.code!=='KeyF'||event.metaKey||event.ctrlKey||event.altKey)return;
  if(event.shiftKey&&!event.target.closest('input,select,textarea,[contenteditable="true"]')){
    event.preventDefault();if(!event.repeat)toggleFullscreen();return;
  }
  if(!firstPerson.active&&event.target===renderer.domElement){event.preventDefault();if(!event.repeat)fit();}
});
$('save').onclick=async()=>{
  if(!active||!model)return;const selected=active;$('save').disabled=true;
  try{
    renderer.render(scene,camera);const blob=await new Promise(resolve=>renderer.domElement.toBlob(resolve,'image/png'));
    const response=await fetch(`/api/snapshot/${encodeURIComponent(selected.experiment.id)}/${encodeURIComponent(selected.item.id)}`,{method:'POST',body:blob});
    if(!response.ok)throw new Error('Could not save this view.');
    const result=await response.json();$('notice').textContent='Saved '+result.saved;
  }catch(error){$('notice').textContent=error.message;}
  finally{$('save').disabled=!model;}
};
renderer.domElement.addEventListener('dblclick',event=>{
  if(!model||rings.active||firstPerson.active)return;
  const r=renderer.domElement.getBoundingClientRect(),ray=new THREE.Raycaster();
  ray.setFromCamera(new THREE.Vector2((event.clientX-r.left)/r.width*2-1,1-(event.clientY-r.top)/r.height*2),camera);
  const hit=ray.intersectObject(model,true)[0];if(!hit)return;
  controls.target.copy(hit.point);syncOrbitFrame(controls);controls.update();invalidate();rememberView();
  $('notice').textContent='Rotation pivot moved to the selected surface. Fit restores the whole mesh.';
});
controls.addEventListener('change',invalidate);controls.addEventListener('end',rememberView);
window.addEventListener('beforeunload',rememberView);
new ResizeObserver(()=>{const w=viewport.clientWidth,h=viewport.clientHeight;if(!w||!h)return;rings.cancel();camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h);invalidate();}).observe(viewport);
let previousTime=performance.now();
function animate(time=performance.now()){requestAnimationFrame(animate);firstPerson.update((time-previousTime)/1000);previousTime=time;if(controls.enabled)controls.update();if(dirty){renderer.render(scene,camera);rings.render();dirty=false;}}
animate();refresh();
