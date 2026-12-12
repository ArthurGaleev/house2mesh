// Camera math and navigation events; no browser or private reconstruction data is needed.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {resolve} from 'node:path';

const root=resolve(import.meta.dirname,'..');
const threeURL=pathToFileURL(resolve(root,'.cache/viewer/three-r180/build/three.module.js')).href;
const THREE=await import(threeURL);
async function moduleWithThree(path){
  const code=(await readFile(resolve(root,path),'utf8')).replace(/from 'three'/g,`from '${threeURL}'`);
  return import('data:text/javascript;base64,'+Buffer.from(code).toString('base64'));
}
const {OrbitControls}=await moduleWithThree('.cache/viewer/three-r180/examples/jsm/controls/OrbitControls.js');
const {preserveOrbitVertical,syncOrbitFrame}=await moduleWithThree('house2mesh/web/rotation-controls.js');

for(const axis of [[1,0,0],[0,1,0],[0,0,1]]){
  const camera=new THREE.PerspectiveCamera(43,1,.01,100);
  camera.position.set(8,10,12);camera.lookAt(0,0,0);
  const controls=new OrbitControls(camera,null),vertical=new THREE.Vector3(0,1,0);
  preserveOrbitVertical(controls,vertical);
  const rotation=new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(...axis),.7);
  camera.position.applyQuaternion(rotation);camera.up.applyQuaternion(rotation);camera.lookAt(controls.target);
  const before=camera.quaternion.clone(),position=camera.position.clone();
  syncOrbitFrame(controls);controls.update();
  assert.ok(camera.position.distanceTo(position)<1e-10,'A ring-to-orbit transition must preserve position');
  assert.ok(camera.quaternion.angleTo(before)<1e-7,'A ring-to-orbit transition must preserve screen orientation');
  const height=camera.position.dot(vertical),distance=camera.position.length();
  controls._sphericalDelta.theta=.01;controls.update();
  assert.ok(Math.abs(camera.position.dot(vertical)-height)<1e-10,'Horizontal dragging must orbit about the saved vertical');
  assert.ok(Math.abs(camera.position.length()-distance)<1e-10,'Orbit must preserve distance');
  assert.ok(camera.quaternion.angleTo(before)<.02,'A small drag must produce a small rotation');
  const stable=camera.quaternion.clone();
  for(let i=0;i<100;i++)controls.update();
  assert.ok(camera.quaternion.angleTo(stable)<1e-7,'An idle camera must not accumulate roll');
}
console.log('Passed red, green and blue ring transitions, vertical orbit and idle stability.');

const {lookFirstPerson,moveFirstPerson,attachFirstPerson}=await moduleWithThree('house2mesh/web/first-person-controls.js');
const camera=new THREE.PerspectiveCamera(43,1,.01,100),up=new THREE.Vector3(0,1,0);
camera.position.set(4,2,8);camera.lookAt(0,1,0);
const controls=new OrbitControls(camera,null);
preserveOrbitVertical(controls,up);
const start=camera.position.clone();
lookFirstPerson(camera,up,40,25);
assert.ok(camera.position.distanceTo(start)<1e-12,'Looking must not move the eye');
const facing=camera.getWorldDirection(new THREE.Vector3());
moveFirstPerson(camera,up,new Set(['KeyW']),2);
assert.ok(camera.position.clone().sub(start).distanceTo(facing.multiplyScalar(2))<1e-10,'W must move along the viewing direction');
const eye=camera.position.clone();
moveFirstPerson(camera,up,new Set(['KeyW','KeyD']),2);
assert.ok(Math.abs(camera.position.distanceTo(eye)-2)<1e-10,'Diagonal movement must not be faster');
for(const [letter,arrow] of [['KeyW','ArrowUp'],['KeyA','ArrowLeft'],['KeyS','ArrowDown'],['KeyD','ArrowRight']]){
  const a=camera.clone(),b=camera.clone(),both=camera.clone();
  moveFirstPerson(a,up,new Set([letter]),2);moveFirstPerson(b,up,new Set([arrow]),2);
  moveFirstPerson(both,up,new Set([letter,arrow]),2);
  assert.ok(a.position.distanceTo(b.position)<1e-10,'Arrow keys must match WASD directions');
  assert.ok(a.position.distanceTo(both.position)<1e-10,'Holding both aliases must not double movement');
}
controls.target.copy(camera.position).addScaledVector(camera.getWorldDirection(new THREE.Vector3()),4);
const pose=camera.quaternion.clone(),position=camera.position.clone();
syncOrbitFrame(controls);controls.update();
assert.ok(camera.position.distanceTo(position)<1e-10);
assert.ok(camera.quaternion.angleTo(pose)<1e-7,'Returning to orbit must preserve the first-person view');
console.log('Passed first-person look, movement and return to orbit.');

function emit(target,type,values={}){
  const event=new Event(type,{cancelable:true});Object.assign(event,values);target.dispatchEvent(event);return event;
}
function navigationHarness(){
  const doc=new EventTarget(),win=new EventTarget(),canvas=new EventTarget();
  globalThis.document=doc;globalThis.window=win;
  doc.pointerLockElement=null;doc.hidden=false;
  const setLock=value=>{doc.pointerLockElement=value;emit(doc,'pointerlockchange');};
  doc.exitPointerLock=()=>setLock(null);
  const captured=new Set();canvas.style={};canvas.focus=()=>{};
  const classes=new Set();canvas.classList={toggle:(name,on)=>on?classes.add(name):classes.delete(name),contains:name=>classes.has(name)};
  canvas.hasPointerCapture=id=>captured.has(id);
  canvas.setPointerCapture=id=>captured.add(id);canvas.releasePointerCapture=id=>captured.delete(id);
  const camera=new THREE.PerspectiveCamera(43,1,.01,100);
  camera.position.set(4,2,8);camera.lookAt(0,1,0);
  const controls=new OrbitControls(camera,null),vertical=new THREE.Vector3(0,1,0),captureChanges=[];
  preserveOrbitVertical(controls,vertical);
  let requests=0;
  canvas.requestPointerLock=()=>{requests++;}; // Legacy browsers return void; grant arrives later.
  const fp=attachFirstPerson({camera,controls,canvas,vertical,radius:()=>10,
    syncOrbit:()=>syncOrbitFrame(controls),invalidate:()=>{},onEnd:()=>{},
    onExit:()=>fp.setActive(false),onCaptureChange:value=>captureChanges.push(value)});
  return {doc,win,canvas,camera,controls,fp,captureChanges,setLock,get requests(){return requests;}};
}
const h=navigationHarness();h.fp.setActive(true);
assert.equal(h.requests,1,'Entering first person must request capture immediately');
assert.equal(h.canvas.classList.contains('first-person'),true,'First person must hide the cursor over the canvas');
assert.equal(h.fp.capturePending,true);assert.equal(h.controls.enabled,false);
h.setLock(h.canvas);assert.equal(h.fp.locked,true);assert.equal(h.fp.capturePending,false);
const beforeLook=h.camera.quaternion.clone(),beforeMove=h.camera.position.clone();
emit(h.doc,'mousemove',{movementX:40,movementY:25,buttons:0});
assert.ok(h.camera.quaternion.angleTo(beforeLook)>.01,'Captured mouse movement must look without a held button');
assert.ok(h.camera.position.distanceTo(beforeMove)<1e-10,'Mouse look must not move the eye');
const key=emit(h.canvas,'keydown',{code:'ArrowUp'});h.fp.update(.05);
assert.equal(key.defaultPrevented,true,'Arrow movement must not scroll the page');
assert.ok(h.camera.position.distanceTo(beforeMove)>.01);
const exitPose=h.camera.quaternion.clone(),exitPosition=h.camera.position.clone();
emit(h.canvas,'keydown',{code:'Escape'});
assert.equal(h.fp.active,false);assert.equal(h.doc.pointerLockElement,null);assert.equal(h.controls.enabled,true);
assert.equal(h.canvas.classList.contains('first-person'),false,'Escape must restore the cursor');
assert.ok(h.camera.quaternion.angleTo(exitPose)<1e-7,'Escape must preserve the view');
h.fp.update(.05);assert.ok(h.camera.position.distanceTo(exitPosition)<1e-10,'Escape must clear held movement');
h.fp.setActive(true);h.setLock(h.canvas);h.setLock(null);
assert.equal(h.fp.active,false,'Browser capture loss must exit even without an Escape key event');
for(const reason of ['blur','visibilitychange']){
  h.fp.setActive(true);h.setLock(h.canvas);emit(h.canvas,'keydown',{code:'ArrowRight'});
  if(reason==='visibilitychange')h.doc.hidden=true;
  emit(reason==='blur'?h.win:h.doc,reason);h.doc.hidden=false;
  assert.equal(h.fp.active,false,'Leaving the window or tab must exit first person');
  h.fp.setActive(true);h.setLock(h.canvas);const stopped=h.camera.position.clone();h.fp.update(.05);
  assert.ok(h.camera.position.distanceTo(stopped)<1e-10,'Re-entering must not resume a held movement key');
  h.fp.setActive(false);
}
h.fp.setActive(true);h.fp.setActive(false);h.setLock(h.canvas);
assert.equal(h.doc.pointerLockElement,null,'A capture granted after exit must be released');

const fallback=navigationHarness();
fallback.canvas.requestPointerLock=()=>Promise.reject(new Error('Capture denied'));
fallback.fp.setActive(true);await Promise.resolve();
assert.equal(fallback.fp.active,true);assert.equal(fallback.fp.capturePending,false);
assert.deepEqual(fallback.captureChanges,[false],'Capture denial must report the in-canvas fallback');
const fallbackPose=fallback.camera.quaternion.clone();
emit(fallback.canvas,'pointerenter',{pointerType:'mouse',clientX:10,clientY:10});
emit(fallback.canvas,'pointermove',{pointerType:'mouse',buttons:0,clientX:25,clientY:15});
assert.ok(fallback.camera.quaternion.angleTo(fallbackPose)>.01,'Mouse look must work without a button when capture is denied');
emit(fallback.canvas,'pointerleave');const reentryPose=fallback.camera.quaternion.clone();
emit(fallback.canvas,'pointerenter',{pointerType:'mouse',clientX:500,clientY:500});
emit(fallback.canvas,'pointermove',{pointerType:'mouse',buttons:0,clientX:500,clientY:500});
assert.ok(fallback.camera.quaternion.angleTo(reentryPose)<1e-7,'Re-entering the canvas must not jump the view');
fallback.fp.setActive(false);
console.log('Passed pointer capture, button-free look, arrows, Escape, focus loss, late capture and in-canvas fallback.');
