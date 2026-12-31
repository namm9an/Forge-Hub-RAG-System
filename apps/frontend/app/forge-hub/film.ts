import * as T from 'three';
import { gsap } from 'gsap';
import { evidence } from './evidence';

const frameWidth = 960,
  frameHeight = 640;

// Four exposures on each continuous strip. Type and perforations bend with the emulsion.
function negative(images: HTMLImageElement[], second: boolean) {
  const canvas = document.createElement('canvas');
  canvas.width = frameWidth * 4;
  canvas.height = frameHeight;
  const pen = canvas.getContext('2d')!;
  const side = second ? 0 : 1;
  for (let index = 0; index < 4; index++) {
    pen.save();
    pen.translate(frameWidth * index, 0);
    const base = pen.createLinearGradient(0, 0, 0, 640);
    base.addColorStop(0, '#b98451');
    base.addColorStop(0.025, '#3b2316');
    base.addColorStop(0.48, '#100d0a');
    base.addColorStop(0.975, '#482d19');
    base.addColorStop(1, '#d7a367');
    pen.fillStyle = base;
    pen.fillRect(0, 0, 960, 640);
    const art = images[Number(second || index === 3)];
    pen.filter = 'grayscale(1) sepia(0.33) contrast(1.1)';
    const h = art.naturalHeight,
      w = art.naturalWidth;
    const zoom = Math.max(916 / w, 454 / h) * (1 + index * 0.19);
    pen.drawImage(
      art,
      (w - 916 / zoom) / 2,
      (h - 454 / zoom) / 2,
      916 / zoom,
      454 / zoom,
      22,
      93,
      916,
      454
    );
    pen.filter = 'none';
    const shade = pen.createLinearGradient(0, 93, 0, 547);
    shade.addColorStop(0, 'rgba(13,9,5,.05)');
    shade.addColorStop(0.36, 'rgba(14,9,3,.46)');
    shade.addColorStop(1, 'rgba(12,8,4,.97)');
    pen.fillStyle = shade;
    pen.fillRect(22, 93, 916, 454);
    pen.strokeStyle = '#f6c48799';
    pen.strokeRect(22, 93, 916, 454);
    for (let i = 0; i < 16; i++) {
      for (const y of [19, 589]) {
        pen.beginPath();
        pen.roundRect(12 + 60 * i, y, 36, 32, 6);
        pen.save();
        pen.clip();
        pen.clearRect(10 + 60 * i, y, 40, 32);
        pen.restore();
        pen.stroke();
      }
    }
    pen.font = 'bold 21px monospace';
    pen.fillStyle = '#ffbc66';
    pen.fillText('FH   /   ANATOMY', 30, 80);
    pen.fillText((second ? 'B' : 'A') + '   0' + (index + 1) + '   ▶', 794, 80);
    pen.fillText('35 MM', 30, 573);
    for (let i = 0; i < 64; i++) pen.fillRect(660 + i * 4, 553, i % 3 === 0 ? 3 : 1, 19);
    pen.fillStyle = '#fff7e6';
    if (index < 2) {
      const [label, phrase] = (index === 0 ? evidence.meaning : evidence.keywords)[side];
      pen.fillStyle = '#130b0570';
      pen.fillRect(22, 93, 916, 454);
      pen.textAlign = 'center';
      pen.fillStyle = '#fff7e6';
      pen.font = '500 ' + (index === 1 ? 142 : 82) + 'px Melodrama, Georgia';
      pen.fillText(phrase, 480, 345, 822);
      pen.fillStyle = '#ffbc66';
      pen.font = 'bold 37px Nunito';
      pen.fillText(label, 480, 494);
    } else if (index === 2) {
      // Both strips arrive with the same two guides in the shared exposure.
      pen.fillStyle = '#130b0580';
      pen.fillRect(22, 93, 916, 454);
      pen.fillStyle = '#ffbc66';
      pen.font = 'bold 32px Nunito';
      pen.fillText('One shortlist', 76, 182);
      for (const [i, [report, page]] of evidence.shortlist.entries()) {
        const y = 325 + i * 126;
        pen.font = '500 84px Melodrama, Georgia';
        pen.fillStyle = '#fff7e6';
        pen.fillText(report, 76, y, 565);
        pen.textAlign = 'right';
        pen.fillText(page, 876, y);
        pen.textAlign = 'left';
      }
      pen.fillStyle = '#ff725b';
      pen.fillRect(76, 353, 800, 3);
    } else if (!second) {
      pen.fillStyle = '#130b0580';
      pen.fillRect(22, 93, 916, 454);
      pen.fillStyle = '#fff7e6';
      pen.font = '500 78px Melodrama, Georgia';
      evidence.quote.forEach((line, i) => pen.fillText(line, 65, 276 + 96 * i, 830));
      pen.fillStyle = '#ffbc66';
      pen.font = 'bold 32px Nunito';
      pen.fillText('Citation guide    /    p. 2', 65, 495);
    } else {
      pen.font = '500 110px Melodrama, Georgia';
      pen.fillText('The original page', 63, 420, 828);
    }
    pen.restore();
  }
  const map = new T.CanvasTexture(canvas);
  map.wrapS = T.RepeatWrapping;
  map.anisotropy = 4;
  return map;
}

export function mountFilm(canvas: HTMLCanvasElement, stage: number, images: HTMLImageElement[]) {
  const context = canvas.getContext('webgl2', { alpha: true, antialias: true });
  if (!context) return;
  // A canvas reused after scrolling away can retain pixel-store flags from its last 2D texture.
  context.pixelStorei(context.UNPACK_FLIP_Y_WEBGL, false);
  context.pixelStorei(context.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  const renderer = new T.WebGLRenderer({ canvas, context, alpha: true, antialias: true });
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera(40, 1, 0.01, 12);
  const poses = new T.Vector4(0, 0, 0, 0).setComponent(stage, 1);
  const pointer = new T.Vector2();
  const lens = new T.Vector3();
  const size = new T.Vector2();
  const time = { value: 0 };
  const slide = { value: stage };
  const exposure = { value: 0 };

  const film = new T.PlaneGeometry(2, 1, 168, 8);
  const strips = [false, true].map((second) => {
    const material = new T.ShaderMaterial({
      side: T.DoubleSide,
      transparent: true,
      uniforms: {
        sheet: { value: negative(images, second) },
        side: { value: second ? -1 : 1 },
        pose: { value: poses },
        pointer: { value: pointer },
        lens: { value: lens },
        size: { value: size },
        time,
        slide,
        exposure,
      },
      vertexShader: `
        uniform vec4 pose;
        uniform float time,side,slide;
        uniform vec2 pointer;
        varying vec2 coord;
        varying float light;
        varying float joinFade;
        void main(){
          float u=position.x;
          float v=position.y;
          float phase=time*.55;
          float back=step(side,0.);
          float rest=sin(phase+side);
          float arch=cos(u*3.4+rest*.35);
          float focus=1.-dot(pose,pose);
          // The same planes sweep through a curved gate, a pair of readers, a splice and a single enlargement.
          // The two readings bow away from the gate, then lock to one column of perforations.
          float bend=sin(u*3.+rest*.22);
          vec3 search=vec3(u*1.36,-side*(.252+.12*u*u)+.08*bend,
            .065-.31*u*u+.14*side*bend);
          vec3 terms=vec3(u*1.4,-.238*side, .035-.21*u*u);
          float split=1.-smoothstep(-.53,-.12,u);
          vec3 splice=vec3(u*1.35,-side*.28*split+.038*sin(4.*u),
             .05-.12*back-.45*u*u+.10*side*split);
          vec3 closeup=vec3(u*1.85,back*1.9, .12-.84*u*u);
          vec3 p=search*pose.x+terms*pose.y+splice*pose.z+closeup*pose.w;
          float height=dot(pose,vec4(.448,.436,.49-.16*split,.76));
          joinFade=1.-back*pose.z*(1.-split);
          float bank=pose.x*.4*bend+pose.z*.54*side*split+focus*side*1.32;
          p.y+=height*v*cos(bank)+.034*pointer.y*(1.-pose.y);
          p.z+=height*v*sin(bank)+.055*pointer.x*u+focus*.19;
          p.x+=.036*pointer.x*(1.-pose.y);
          float lengthX=dot(pose,vec4(1.36,1.4,1.35,1.85));
          float frame=u*lengthX/(1.5*height);
          float offset=(.025*rest+.095*pointer.x)*(.38*pose.x+split*pose.z);
          coord=vec2((.5+slide+frame+side*(offset+focus*.27))/4.,uv.y);
          float gleam=pow(max(0.,cos(5.*u-1.7*pointer.x+rest*1.5)),18.);
          light=.94+.11*arch+.18*gleam;
          gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);
        }
      `,
      fragmentShader: `
        uniform sampler2D sheet;
        uniform vec3 lens;
        uniform vec4 pose;
        uniform float exposure;
        uniform vec2 size;
        varying vec2 coord;
        varying float light;
        varying float joinFade;
        void main(){
          vec2 delta=gl_FragCoord.xy-lens.xy*size;
          float d=length(delta)/min(size.x,size.y);
          // Taper magnification to zero at the rim so text remains continuous.
          float glass=(1.-smoothstep(.04,.135,d))*lens.z;
          vec2 local=dFdx(coord)*delta.x+dFdy(coord)*delta.y;
          vec2 uv=coord-.22*local*glass;
          vec4 ink=texture2D(sheet,uv);
          // Keep the projected light and registration marks attached to the moving film.
          float x=uv.x*4.;
          float gate=1.-smoothstep(.45,.57,abs(x-.5-pose.y));
          float reveal=mix(-.18,1.18,exposure);
          float beam=1.-smoothstep(.0,.115,abs(x-reveal));
          float developed=1.-smoothstep(reveal-.14,reveal+.14,x);
          float reading=pose.x+pose.y;
          ink.rgb*=1.-reading*(1.-gate)*.62;
          ink.rgb*=1.+gate*pose.x*(.32*beam-.48*(1.-developed));
          vec2 printPos=vec2(fract(x),1.-uv.y);
          float score=smoothstep(.74,1.,pose.y);
          float spanX=abs(printPos.x-.5);
          float y=abs(printPos.y-.485);
          float mark=1.-smoothstep(.003,.007,abs(spanX-mix(.405,.281,score)));
          float caps=1.-smoothstep(.003,.008,abs(y-.18));
          float brackets=max(mark*step(y,.185),caps*step(abs(spanX-mix(.38,.256,score)),.03));
          float line=(1.-smoothstep(.003,.008,abs(printPos.y-.626)))*step(spanX,.24);
          float accent=max(score*brackets,pose.x*developed*line);
          ink.rgb=mix(ink.rgb,vec3(1.,.42,.32),accent*gate);
          float stroke=smoothstep(.56,1.,pose.w);
          float underline=(1.-smoothstep(.002,.006,abs(printPos.y-.62)))*step(.07,printPos.x)*step(printPos.x,.07+.855*stroke);
          float finalFrame=1.-smoothstep(.46,.54,abs(x-3.5));
          ink.rgb*=1.-pose.w*(1.-finalFrame)*.75;
          ink.rgb=mix(ink.rgb,vec3(1.,.42,.32),underline*finalFrame);
          ink.a*=joinFade;
          float rim=(1.-smoothstep(.001,.003,abs(d-.133)))*lens.z;
          if(ink.a<.01)discard;
          gl_FragColor=vec4(ink.rgb*(light+.11*glass)+rim*vec3(.46,.37,.23),ink.a);
        }
      `,
    });
    const mesh = new T.Mesh(film, material);
    mesh.frustumCulled = false;
    scene.add(mesh);
    return material;
  });
  function resize() {
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!w || !h) return;
    camera.aspect = w / h;
    camera.position.z =
      Math.max(0.55, 0.76 / camera.aspect) / Math.tan((camera.fov * Math.PI) / 360);
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(Math.min(devicePixelRatio, 1.6));
    renderer.setSize(w, h, false);
    renderer.getDrawingBufferSize(size);
  }
  function expose() {
    gsap.fromTo(
      exposure,
      { value: 0 },
      { value: 1, duration: 1.05, ease: 'power2.inOut', overwrite: true }
    );
  }
  function render(_: number, delta: number) {
    time.value += Math.min(delta, 50) / 1000;
    renderer.render(scene, camera);
  }
  const sizes = new ResizeObserver(resize);
  sizes.observe(canvas);
  const observer = new IntersectionObserver(([entry]) => {
    if (entry.isIntersecting) {
      gsap.ticker.add(render);
      if (poses.x === 1) expose();
    } else gsap.ticker.remove(render);
  });
  observer.observe(canvas);
  const dim = gsap
    .delayedCall(1.35, () => gsap.to(lens, { z: 0, duration: 0.32, overwrite: true }))
    .pause();
  function move(event: PointerEvent) {
    if (lens.z < 1) gsap.to(lens, { z: 1, duration: 0.18, overwrite: true });
    dim.restart(true);
    const box = canvas.getBoundingClientRect();
    lens.x = (event.clientX - box.left) / box.width;
    lens.y = 1 - (event.clientY - box.top) / box.height;

    gsap.to(pointer, {
      x: (2 * (event.clientX - box.left)) / box.width - 1,
      y: 1 - (2 * (event.clientY - box.top)) / box.height,
      duration: 0.46,
      overwrite: true,
    });
  }
  function reset() {
    dim.pause();
    gsap.to(lens, { z: 0, duration: 0.18, overwrite: true });
    gsap.to(pointer, { x: 0, y: 0, duration: 0.64, overwrite: true });
  }
  canvas.addEventListener('pointermove', move);
  canvas.addEventListener('pointerleave', reset);
  resize();
  return {
    show(i: number) {
      if (i === 0 && slide.value !== 0) expose();
      reset();
      const motion = { duration: 1.08, ease: 'power3.inOut', overwrite: true };
      gsap.to(poses, { x: +(i === 0), y: +(i === 1), z: +(i === 2), w: +(i === 3), ...motion });
      gsap.to(slide, { value: i, ...motion });
    },
    dispose() {
      dim.kill();
      canvas.removeEventListener('pointermove', move);
      canvas.removeEventListener('pointerleave', reset);
      gsap.killTweensOf([lens, pointer, poses, slide, exposure]);
      gsap.ticker.remove(render);
      observer.disconnect();
      sizes.disconnect();
      film.dispose();
      strips.forEach((material) => {
        material.uniforms.sheet.value.dispose();
        material.dispose();
      });
      renderer.dispose();
    },
  };
}
