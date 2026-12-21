import * as T from 'three';
import { gsap } from 'gsap';

const frameWidth = 960,
  frameHeight = 640;

// Four exposures on each continuous strip. Type and perforations bend with the emulsion.
function negative(images: HTMLImageElement[], second: boolean) {
  const canvas = document.createElement('canvas');
  canvas.width = frameWidth * 4;
  canvas.height = frameHeight;
  const pen = canvas.getContext('2d')!;
  const titles = second
    ? ['Same cameras', '96%', 'Random split', 'Training sites']
    : ['Unseen sites', '71%', 'New locations', 'Camera overlap'];
  titles.forEach((title, index) => {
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
    pen.fillText('FH   /   WILDLIFE ID', 30, 80);
    pen.fillText((second ? 'B' : 'A') + '   0' + (index + 1) + '   ▶', 794, 80);
    pen.fillText('35 MM', 30, 573);
    for (let i = 0; i < 64; i++) pen.fillRect(660 + i * 4, 553, i % 3 === 0 ? 3 : 1, 19);
    pen.fillStyle = '#fff7e6';
    if (index === 3 && !second) {
      pen.fillStyle = '#130b0580';
      pen.fillRect(22, 93, 916, 454);
      pen.fillStyle = '#fff7e6';
      pen.font = '500 79px Melodrama, Georgia';
      pen.fillText('Training and test images', 65, 286, 830);
      pen.fillText('came from the same cameras.', 65, 382, 830);
      pen.fillStyle = '#ff725b';
      pen.fillRect(466, 400, 422, 5);
      pen.fillStyle = '#fff7e6';
      pen.font = '31px Nunito';
      pen.fillText('Random split    /    Evaluation report', 67, 503);
    } else {
      pen.font = '500 ' + (index === 1 ? 245 : 126) + 'px Melodrama, Georgia';
      pen.fillText(title, 63, 431, 828);
      pen.font = '36px Nunito';
      pen.fillText(
        index === 2
          ? second
            ? 'Keyword search'
            : 'Semantic search'
          : second
            ? 'Random split'
            : 'Location holdout',
        68,
        506
      );
    }
    pen.restore();
  });
  const map = new T.CanvasTexture(canvas);
  map.wrapS = T.RepeatWrapping;
  map.anisotropy = 4;
  return map;
}

export function mountFilm(canvas: HTMLCanvasElement, stage: number, images: HTMLImageElement[]) {
  const context = canvas.getContext('webgl2', { alpha: true, antialias: true });
  if (!context) return;
  const renderer = new T.WebGLRenderer({ canvas, context, alpha: true, antialias: true });
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera(40, 1, 0.01, 12);
  const poses = new T.Vector4(0, 0, 0, 0).setComponent(stage, 1);
  const pointer = new T.Vector2();
  const lens = new T.Vector3();
  const size = new T.Vector2();
  const time = { value: 0 };
  const slide = { value: stage };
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
      },
      vertexShader: `
        uniform vec4 pose;
        uniform float time,side,slide;
        uniform vec2 pointer;
        varying vec2 coord;
        varying float light;
        void main(){
          float u=position.x;
          float v=position.y;
          float phase=time*.55;
          float back=step(side,0.);
          float rest=sin(phase+side);
          float arch=cos(u*3.4+rest*.35);
          float focus=1.-dot(pose,pose);
          // The same planes sweep through a curved gate, a pair of readers, a splice and a single enlargement.
          vec3 search=vec3(u*1.34,-side*.266+u*.31*side+.13*sin(u*4.+side+rest*.28),
            .06-.32*back-.42*(1.-arch)+.23*sin(u*3.5+side));
          vec3 terms=vec3(u*1.4,-.239*side+.065*u, .025-.22*u*u);
          vec3 splice=vec3(u*1.35, -side*(.235-.23*smoothstep(.03,.55,u))-.015+.11*u,
            -.04-.11*back-.28*sin(3.8*u+rest*.2)*side);
          vec3 closeup=vec3(u*1.85,back*1.9+.028*u, .12-.16*u*u);
          vec3 p=search*pose.x+terms*pose.y+splice*pose.z+closeup*pose.w;
          float height=dot(pose,vec4(.49-.10*back,.426,.42,.76));
          float bank=pose.x*.55*sin(3.*u+rest*.4)+pose.z*.5*sin(u*3.5)+focus*side*1.55;
          p.y+=height*v*cos(bank)+.018*rest+.034*pointer.y;
          p.z+=height*v*sin(bank)+.055*pointer.x*u+.027*rest+focus*.19;
          p.x+=.036*pointer.x;
          float lengthX=dot(pose,vec4(1.34,1.4,1.35,1.85));
          float frame=u*lengthX/(1.5*height);
          coord=vec2((.5+slide+frame+side*(.025*rest+.095*pointer.x)+focus*side*1.25)/4.,uv.y);
          float gleam=pow(max(0.,cos(5.*u-1.7*pointer.x+rest*1.5)),18.);
          light=.94+.11*arch-.27*back*pose.x+.18*gleam;
          gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);
        }
      `,
      fragmentShader: `
        uniform sampler2D sheet;
        uniform vec3 lens;
        uniform vec2 size;
        varying vec2 coord;
        varying float light;
        void main(){
          vec2 delta=gl_FragCoord.xy-lens.xy*size;
          float d=length(delta)/min(size.x,size.y);
          float glass=(1.-smoothstep(.125,.138,d))*lens.z;
          vec2 local=dFdx(coord)*delta.x+dFdy(coord)*delta.y;
          vec4 ink=texture2D(sheet,coord-.32*local*glass);
          float rim=(1.-smoothstep(.001,.003,abs(d-.133)))*lens.z;
          if(ink.a<.35)discard;
          gl_FragColor=vec4(ink.rgb*(light+.11*glass)+rim*vec3(.9,.74,.46),ink.a);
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
  function render(_: number, delta: number) {
    time.value += Math.min(delta, 50) / 1000;
    renderer.render(scene, camera);
  }
  const sizes = new ResizeObserver(resize);
  sizes.observe(canvas);
  const observer = new IntersectionObserver(([entry]) => {
    if (entry.isIntersecting) gsap.ticker.add(render);
    else gsap.ticker.remove(render);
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
      reset();
      const motion = { duration: 1.08, ease: 'power3.inOut', overwrite: true };
      gsap.to(poses, { x: +(i === 0), y: +(i === 1), z: +(i === 2), w: +(i === 3), ...motion });
      gsap.to(slide, { value: i, ...motion });
    },
    dispose() {
      dim.kill();
      canvas.removeEventListener('pointermove', move);
      canvas.removeEventListener('pointerleave', reset);
      gsap.killTweensOf([lens, pointer, poses, slide]);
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
