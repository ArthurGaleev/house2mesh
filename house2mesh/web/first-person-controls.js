import * as THREE from 'three';

export function lookFirstPerson(camera,vertical,dx,dy){
  camera.quaternion.premultiply(new THREE.Quaternion().setFromAxisAngle(vertical,-dx*.004));
  const forward=camera.getWorldDirection(new THREE.Vector3());
  const right=new THREE.Vector3().crossVectors(forward,vertical).normalize();
  const pitch=Math.asin(THREE.MathUtils.clamp(forward.dot(vertical),-1,1));
  const next=THREE.MathUtils.clamp(pitch-dy*.004,-Math.PI/2+.001,Math.PI/2-.001);
  camera.quaternion.premultiply(new THREE.Quaternion().setFromAxisAngle(right,next-pitch)).normalize();
  camera.up.set(0,1,0).applyQuaternion(camera.quaternion);
  camera.updateMatrixWorld();
}

export function moveFirstPerson(camera,vertical,keys,distance){
  const forward=camera.getWorldDirection(new THREE.Vector3());
  const right=new THREE.Vector3().crossVectors(forward,vertical).normalize();
  const held=(...codes)=>Number(codes.some(code=>keys.has(code)));
  const direction=new THREE.Vector3().addScaledVector(forward,held('KeyW','ArrowUp')-held('KeyS','ArrowDown'))
    .addScaledVector(right,held('KeyD','ArrowRight')-held('KeyA','ArrowLeft'))
    .addScaledVector(vertical,Number(keys.has('KeyE'))-Number(keys.has('KeyQ')));
  if(!direction.lengthSq())return false;
  camera.position.addScaledVector(direction.normalize(),distance);
  camera.updateMatrixWorld();return true;
}

export function attachFirstPerson({camera,controls,canvas,vertical,radius,syncOrbit,invalidate,onEnd,onExit,onCaptureChange=()=>{}}){
  let active=false,locked=false,capturePending=false,drag=null,hover=null,focusDistance=1,captureVersion=0;
  const keys=new Set(),movement=new Set(['KeyW','KeyA','KeyS','KeyD','ArrowUp','ArrowDown','ArrowLeft','ArrowRight','KeyQ','KeyE','ShiftLeft','ShiftRight']);
  const consume=e=>{e.preventDefault();e.stopImmediatePropagation();};
  function targetAhead(){
    controls.target.copy(camera.position).addScaledVector(camera.getWorldDirection(new THREE.Vector3()),focusDistance);
  }
  function stop(){
    keys.clear();hover=null;
    if(drag!==null){const id=drag.id;drag=null;if(canvas.hasPointerCapture(id))canvas.releasePointerCapture(id);}
    onEnd();
  }
  function captureMouse(){
    const version=++captureVersion;
    capturePending=true;
    const unavailable=()=>{if(active&&version===captureVersion&&!locked){capturePending=false;onCaptureChange(false);}};
    if(!canvas.requestPointerLock){unavailable();return;}
    try{
      // Call inside the mode button's user gesture. Some browsers return void,
      // others a Promise; pointerlockchange remains the source of truth.
      canvas.requestPointerLock()?.catch(unavailable);
    }catch{unavailable();}
  }
  function setActive(value){
    if(active===value)return;
    stop();active=value;canvas.classList.toggle('first-person',active);syncOrbit();controls.enabled=!active;
    if(active){
      focusDistance=Math.max(camera.position.distanceTo(controls.target),radius()*.02);
      canvas.focus({preventScroll:true});
      captureMouse();
    }else{
      captureVersion++;capturePending=false;
      if(document.pointerLockElement===canvas)document.exitPointerLock();
      controls.update();
    }
    invalidate();
  }
  document.addEventListener('pointerlockchange',()=>{
    const wasLocked=locked;locked=document.pointerLockElement===canvas;
    if(locked&&!active){document.exitPointerLock();return;}
    if(locked){capturePending=false;stop();canvas.focus({preventScroll:true});onCaptureChange(true);}
    else if(wasLocked&&active)onExit();
  });
  document.addEventListener('pointerlockerror',()=>{if(active&&!locked){capturePending=false;onCaptureChange(false);}});
  document.addEventListener('mousemove',e=>{
    if(!active||!locked)return;
    lookFirstPerson(camera,vertical,e.movementX,e.movementY);targetAhead();invalidate();
  });
  canvas.addEventListener('pointerdown',e=>{
    if(!active||e.button!==0)return;consume(e);
    if(locked)return;
    canvas.focus({preventScroll:true});
    if(e.pointerType!=='touch'){
      if(!capturePending)captureMouse();
      return;
    }
    drag={id:e.pointerId,x:e.clientX,y:e.clientY};canvas.setPointerCapture(e.pointerId);
  },{capture:true});
  canvas.addEventListener('pointerenter',e=>{if(active&&!locked&&e.pointerType!=='touch')hover={x:e.clientX,y:e.clientY};});
  canvas.addEventListener('pointerleave',()=>{hover=null;if(active)onEnd();});
  canvas.addEventListener('pointermove',e=>{
    if(!active||locked)return;
    if(e.pointerType==='touch'){
      if(drag?.id!==e.pointerId)return;consume(e);
      lookFirstPerson(camera,vertical,e.clientX-drag.x,e.clientY-drag.y);
      drag.x=e.clientX;drag.y=e.clientY;
    }else{
      consume(e);
      if(hover)lookFirstPerson(camera,vertical,e.clientX-hover.x,e.clientY-hover.y);
      hover={x:e.clientX,y:e.clientY};
    }
    targetAhead();invalidate();
  },{capture:true});
  for(const event of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(event,e=>{
    if(drag?.id!==e.pointerId)return;consume(e);stop();
  },{capture:true});
  canvas.addEventListener('keydown',e=>{
    if(!active)return;
    if(e.code==='Escape'){consume(e);onExit();return;}
    if(movement.has(e.code)&&!e.metaKey&&!e.ctrlKey&&!e.altKey){consume(e);keys.add(e.code);}
  });
  window.addEventListener('keyup',e=>{keys.delete(e.code);if(active&&movement.has(e.code))onEnd();});
  canvas.addEventListener('blur',()=>{if(active)onExit();else stop();});
  window.addEventListener('blur',()=>{if(active)onExit();else stop();});
  document.addEventListener('visibilitychange',()=>{if(document.hidden){if(active)onExit();else stop();}});
  canvas.addEventListener('wheel',e=>{if(active)e.preventDefault();},{passive:false});
  return {setActive,get active(){return active;},get locked(){return locked;},get capturePending(){return capturePending;},update(seconds){
    if(!active||!keys.size)return;
    const fast=keys.has('ShiftLeft')||keys.has('ShiftRight');
    if(moveFirstPerson(camera,vertical,keys,radius()*.15*(fast?4:1)*Math.min(seconds,.05))){targetAhead();invalidate();}
  }};
}
