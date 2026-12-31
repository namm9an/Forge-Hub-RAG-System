import * as T from 'three';
import { gsap } from 'gsap';

// Only the moving leaf needs a mesh. Underneath it the real pages stay sharp.
export function pageTurn(desk: HTMLElement) {
  const canvas = desk.querySelector('canvas')!;
  const context = canvas.getContext('webgl2', { alpha: true, antialias: true });
  if (!context) return;
  const renderer = new T.WebGLRenderer({ canvas, context, alpha: true, antialias: true });
  const scene = new T.Scene();
  const camera = new T.OrthographicCamera(-1.2, 1.2, 0.75, -0.75, 0.1, 8);
  camera.position.z = 4;
  const geometry = new T.PlaneGeometry(1, 1.25, 52, 8);
  const paper = new T.ShaderMaterial({
    side: T.DoubleSide,
    uniforms: { angle: { value: 0 }, front: { value: null }, back: { value: null } },
    vertexShader: `
   uniform float angle;
   varying vec2 tex;
   varying float light;
   void main(){
     tex=uv;
     // Unroll a circular arc from the spine, preserving the width of the sheet.
     float flex=sin(angle);
     float bend=max(.0001,flex*(1.12-.22*uv.y));
     float root=angle+bend*.62;
     float a=root-bend*uv.x;
     vec3 p=vec3((sin(root)-sin(a))/bend,position.y,(cos(a)-cos(root))/bend);
     p.xy*=1.+.115*p.z;
     light=1.-flex*(.13+.24*sin(a))+.14*flex*pow(abs(cos(a)),6.);
     gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);
   }`,
    fragmentShader: `
    uniform sampler2D front,back;
    varying vec2 tex;
    varying float light;
    void main(){
     vec3 color=gl_FrontFacing?texture2D(front,tex).rgb:texture2D(back,vec2(1.-tex.x,tex.y)).rgb;
     gl_FragColor=vec4(color*light,1.);
    }`,
  });
  const mesh = new T.Mesh(geometry, paper);
  mesh.frustumCulled = false;
  scene.add(mesh);
  let cancel: (() => void) | undefined;
  canvas.addEventListener('webglcontextlost', stop);
  function stop() {
    cancel?.();
  }
  function flip(index: number, dir: number) {
    stop();
    if (
      renderer.getContext().isContextLost() ||
      matchMedia('(prefers-reduced-motion: reduce)').matches
    )
      return;
    const leaf = desk.querySelectorAll<HTMLElement>('.folio')[index];
    const images = Array.from(leaf.querySelectorAll('img'));
    if (images.length !== 2 || images.some((i) => !i.complete || !i.naturalWidth)) return;
    const textures = images.map((img) => {
      const t = new T.Texture(img);
      t.needsUpdate = true;
      return t;
    });
    paper.uniforms.front.value = textures[0];
    paper.uniforms.back.value = textures[1];
    renderer.setPixelRatio(Math.min(1.5, devicePixelRatio));
    renderer.setSize(desk.offsetWidth * 1.2, desk.offsetHeight * 1.2, false);
    canvas.hidden = false;
    leaf.style.visibility = 'hidden';
    const angle = paper.uniforms.angle;
    angle.value = dir > 0 ? 0 : Math.PI;
    const draw = () => renderer.render(scene, camera);
    const tween = gsap.to(angle, {
      value: dir > 0 ? Math.PI : 0,
      duration: 0.76,
      ease: 'power2.inOut',
      onUpdate: draw,
      onComplete: stop,
    });
    cancel = () => {
      tween.kill();
      canvas.hidden = true;
      leaf.style.visibility = '';
      textures.forEach((t) => t.dispose());
      cancel = undefined;
    };
    draw();
  }
  return {
    flip,
    dispose() {
      stop();
      canvas.removeEventListener('webglcontextlost', stop);
      geometry.dispose();
      paper.dispose();
      renderer.dispose();
    },
  };
}
