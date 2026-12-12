/* Desktop axis rotation, adapted from the owner's diploma inspect-rings.js.
 * Camera navigation only: no saved geometry is transformed. Three.js r180. */
import * as THREE from 'three';

const AXES = [
  {name:'x', axis:[1,0,0], u:[0,1,0], v:[0,0,1]},
  {name:'y', axis:[0,1,0], u:[0,0,1], v:[1,0,0]},
  {name:'z', axis:[0,0,1], u:[1,0,0], v:[0,1,0]},
];
const STEPS=96, TAU=Math.PI*2, vector=a=>new THREE.Vector3(...a);
const orbitVerticals=new WeakMap();

export function preserveOrbitVertical(controls,vertical){
  // OrbitControls uses one up vector for both the orbit axis and screen roll.
  // Keep its orbit upright, then restore the existing roll before rendering.
  // Merely replacing camera.up on pointerdown would visibly snap a ring view.
  orbitVerticals.set(controls,vertical);
  const update=controls.update.bind(controls),camera=controls.object;
  controls.update=(...args)=>{
    const outward=camera.position.clone().sub(controls.target).normalize();
    const reference=vertical.clone().addScaledVector(outward,-vertical.dot(outward));
    const rolled=camera.up.clone().addScaledVector(outward,-camera.up.dot(outward));
    const roll=Math.atan2(outward.dot(reference.clone().cross(rolled)),reference.dot(rolled));
    camera.up.copy(vertical);
    const changed=update(...args);
    camera.rotateZ(roll);
    camera.up.set(0,1,0).applyQuaternion(camera.quaternion).normalize();
    camera.updateMatrixWorld();
    return changed;
  };
  syncOrbitFrame(controls);
}

export function syncOrbitFrame(controls) {
  // OrbitControls caches the up-axis transform. Refresh it after a roll or
  // ring drag so the next ordinary drag doesn't snap back to the old frame.
  controls.object.up.normalize();
  controls._quat.setFromUnitVectors(orbitVerticals.get(controls)||controls.object.up,new THREE.Vector3(0,1,0));
  controls._quatInverse.copy(controls._quat).invert();
  controls._sphericalDelta.set(0,0,0); controls._panOffset.set(0,0,0);
  controls._scale=1; controls._performCursorZoom=false;
}

function layout(camera,pivot,width,height,frame) {
  camera.updateMatrixWorld();
  const project=p=>{const q=p.project(camera);return [(q.x+1)*width/2,(1-q.y)*height/2,q.z];};
  const center=project(pivot.clone());
  if(!center.every(Number.isFinite)||center[2]<-1||center[2]>1||height<=0)return null;
  const pixels=Math.min(150,Math.min(width,height)*.27);
  const radius=pixels*2*camera.position.distanceTo(pivot)*Math.tan(THREE.MathUtils.degToRad(camera.fov/2))/height;
  return {center,pixels,radius,width,height,rings:AXES.map(spec=>{
    const axis=vector(spec.axis).applyQuaternion(frame),u=vector(spec.u).applyQuaternion(frame),v=vector(spec.v).applyQuaternion(frame);
    const at=a=>project(pivot.clone().addScaledVector(u,Math.cos(a)*radius).addScaledVector(v,Math.sin(a)*radius));
    return {...spec,axis,u,v,at,points:Array.from({length:STEPS+1},(_,i)=>at(TAU*i/STEPS))};
  })};
}

function hitRing(shape,pointer) {
  if(!shape)return null;
  let best=null;
  for(const ring of shape.rings)for(let i=0;i<STEPS;i++){
    const a=ring.points[i],b=ring.points[i+1];
    if(a[2]<-1||a[2]>1||b[2]<-1||b[2]>1)continue;
    const dx=b[0]-a[0],dy=b[1]-a[1],length=dx*dx+dy*dy;
    const t=length?Math.max(0,Math.min(1,((pointer[0]-a[0])*dx+(pointer[1]-a[1])*dy)/length)):0;
    const distance=Math.hypot(pointer[0]-a[0]-dx*t,pointer[1]-a[1]-dy*t),depth=a[2]+(b[2]-a[2])*t;
    if(distance<=7&&(!best||distance<best.distance-.5||Math.abs(distance-best.distance)<=.5&&depth<best.depth))
      best={ring,distance,depth,angle:TAU*(i+t)/STEPS};
  }
  return best;
}

function planeAngle(drag,pointer){
  const ray=new THREE.Raycaster();
  ray.setFromCamera(new THREE.Vector2(pointer[0]/drag.width*2-1,1-pointer[1]/drag.height*2),drag.camera);
  const point=ray.ray.intersectPlane(drag.plane,new THREE.Vector3());
  if(!point)return null;
  point.sub(drag.pivot);
  return point.length()<drag.radius*.08?null:Math.atan2(point.dot(drag.ring.v),point.dot(drag.ring.u));
}

export function attachRotationRings({camera,controls,canvas,container,enabled,frame,invalidate,onEnd}){
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.classList.add('rotation-rings');svg.setAttribute('aria-hidden','true');svg.setAttribute('hidden','');
  const paths=AXES.map(({name})=>{const p=document.createElementNS(svg.namespaceURI,'path');p.dataset.axis=name;svg.append(p);return p;});
  container.append(svg);
  let shape=null,drag=null,hovered=null;
  const pointer=e=>{const r=canvas.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top];};
  const consume=e=>{e.preventDefault();e.stopImmediatePropagation();};
  const permitted=e=>enabled()&&controls.enabled&&!controls._pointers.length&&e.button===0
    &&e.pointerType!=='touch'&&!e.shiftKey&&!e.ctrlKey&&!e.metaKey&&!e.altKey;
  function render(){
    shape=enabled()?layout(camera,controls.target,canvas.clientWidth,canvas.clientHeight,frame()):null;
    svg.toggleAttribute('hidden',!shape);
    if(!shape)return;
    svg.setAttribute('viewBox',`0 0 ${shape.width} ${shape.height}`);
    paths.forEach((path,i)=>{
      path.setAttribute('d',shape.rings[i].points.map((p,j)=>`${j?'L':'M'}${p[0].toFixed(2)} ${p[1].toFixed(2)}`).join('')+'Z');
      path.classList.toggle('active',drag?.ring.name===AXES[i].name);
      path.classList.toggle('hovered',hovered===AXES[i].name);
    });
  }
  function cancel(){
    hovered=null;canvas.style.cursor='';
    if(!drag)return;
    const id=drag.id;drag=null;hovered=null;controls.enabled=true;
    syncOrbitFrame(controls);canvas.style.cursor='';
    if(canvas.hasPointerCapture(id))canvas.releasePointerCapture(id);
    onEnd();invalidate();
  }
  canvas.addEventListener('pointerdown',e=>{
    if(!permitted(e))return;
    render();const point=pointer(e),hit=hitRing(shape,point);if(!hit)return;
    consume(e);syncOrbitFrame(controls);
    const ring=hit.ring,before=ring.at(hit.angle-.01),after=ring.at(hit.angle+.01);
    let tangent=[after[0]-before[0],after[1]-before[1]];
    if(Math.hypot(...tangent)<shape.pixels*.001)
      tangent=[ring.at(0),ring.at(Math.PI/2)].map(p=>[p[0]-shape.center[0],p[1]-shape.center[1]])
        .sort((a,b)=>Math.hypot(...b)-Math.hypot(...a))[0];
    const length=Math.hypot(...tangent)||1;
    drag={id:e.pointerId,ring,camera:camera.clone(),eye:camera.position.clone(),up:camera.up.clone(),
      pivot:controls.target.clone(),width:shape.width,height:shape.height,radius:shape.radius,pixels:shape.pixels,
      start:point,tangent:tangent.map(n=>n/length),total:0,
      plane:new THREE.Plane().setFromNormalAndCoplanarPoint(ring.axis,controls.target),
      edgeOn:Math.abs(camera.position.clone().sub(controls.target).normalize().dot(ring.axis))<.18};
    drag.camera.updateMatrixWorld();drag.previous=planeAngle(drag,point);
    if(drag.previous===null)drag.edgeOn=true;
    controls.enabled=false;canvas.focus({preventScroll:true});canvas.setPointerCapture(e.pointerId);
    canvas.style.cursor='grabbing';invalidate();
  },{capture:true});
  canvas.addEventListener('pointermove',e=>{
    if(drag){
      if(e.pointerId!==drag.id)return;consume(e);
      const point=pointer(e);let angle;
      if(drag.edgeOn)angle=-((point[0]-drag.start[0])*drag.tangent[0]+(point[1]-drag.start[1])*drag.tangent[1])/drag.pixels;
      else{
        const next=planeAngle(drag,point);
        if(next!==null){const d=next-drag.previous;drag.total+=Math.atan2(Math.sin(d),Math.cos(d));drag.previous=next;}
        angle=-drag.total;
      }
      const q=new THREE.Quaternion().setFromAxisAngle(drag.ring.axis,angle);
      camera.position.copy(drag.eye).sub(drag.pivot).applyQuaternion(q).add(drag.pivot);
      camera.up.copy(drag.up).applyQuaternion(q).normalize();camera.lookAt(drag.pivot);
      syncOrbitFrame(controls);controls.update();invalidate();
    }else{
      const next=!e.buttons&&permitted({...e,button:0,pointerType:e.pointerType,shiftKey:e.shiftKey,ctrlKey:e.ctrlKey,metaKey:e.metaKey,altKey:e.altKey})?hitRing(shape,pointer(e))?.ring.name:null;
      if(next!==hovered){hovered=next;canvas.style.cursor=next?'grab':'';invalidate();}
    }
  },{capture:true});
  for(const event of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(event,e=>{if(drag?.id===e.pointerId){consume(e);cancel();}},{capture:true});
  canvas.addEventListener('pointerleave',()=>{if(!drag){hovered=null;invalidate();}});
  canvas.addEventListener('wheel',cancel,{capture:true,passive:true});
  canvas.addEventListener('dblclick',e=>{if(enabled()&&hitRing(shape,pointer(e)))consume(e);},{capture:true});
  canvas.addEventListener('keydown',e=>{if(e.key==='Escape')cancel();});
  window.addEventListener('blur',cancel);
  return {render,cancel,get active(){return !!drag;}};
}
