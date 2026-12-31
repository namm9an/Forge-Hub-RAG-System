import * as T from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

// The cabinet and peripherals share a single draw call. Tone represents surface reflectance.
function workstation() {
  const parts: T.BufferGeometry[] = [];
  function add(shape: T.BufferGeometry, tone: number) {
    const g = shape.index ? shape.toNonIndexed() : shape;
    g.deleteAttribute('uv');
    g.setAttribute(
      'tone',
      new T.BufferAttribute(new Float32Array(g.attributes.position.count).fill(tone), 1)
    );
    parts.push(g);
  }
  function block(
    x: number,
    y: number,
    z: number,
    w: number,
    h: number,
    d: number,
    tone: number,
    r = 0,
    tilt = 0
  ) {
    const g = r ? new RoundedBoxGeometry(w, h, d, 1, r) : new T.BoxGeometry(w, h, d);
    add(g.rotateX(tilt).translate(x, y, z), tone);
  }
  // A CRT narrows behind the tube, with a seam just behind the faceplate.
  const shell = new RoundedBoxGeometry(4.43, 3.65, 3.62, 5, 0.19);
  const pos = shell.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const depth = T.MathUtils.smoothstep(-pos.getZ(i), -0.86, 1.24);
    pos.setXYZ(
      i,
      pos.getX(i) * (1 - 0.18 * depth),
      pos.getY(i) * (1 - 0.21 * depth) - 0.18 * depth,
      pos.getZ(i)
    );
  }
  shell.computeVertexNormals();
  add(shell.translate(0, 2.31, -0.69), 0.83);
  block(0, 2.31, 1.12, 4.43, 3.65, 0.06, 0.16, 0.03);
  block(0, 2.31, 1.43, 4.54, 3.79, 0.59, 0.98, 0.12);
  block(0, 2.44, 1.71, 4.12, 3.13, 0.09, 0.42, 0.045);
  block(0, 2.44, 1.762, 4.02, 3.03, 0.08, 0.18, 0.039);
  block(0, 2.44, 1.802, 3.92, 2.92, 0.08, 0.04, 0.038);
  // Moulded ventilation slots, power switch, brightness and contrast controls.
  for (let row = 0; row < 5; row++)
    for (let j = 0; j < 24; j++)
      block(-2.22, 0.81 + row * 0.091, 0.92 - j * 0.059, 0.028, 0.043, 0.031, 0.042);
  for (let j = 0; j < 31; j++) block(-1.78 + j * 0.115, 4.14, 0.63, 0.06, 0.016, 0.66, 0.12);
  for (let i = 0; i < 3; i++) block(1.16 + i * 0.19, 0.65, 1.75, 0.14, 0.09, 0.07, 0.53, 0.027);
  block(1.88, 0.65, 1.747, 0.31, 0.19, 0.08, 0.25, 0.04);
  block(1.88, 0.65, 1.78, 0.26, 0.135, 0.05, 1, 0.024);
  block(-1.73, 0.65, 1.74, 0.42, 0.09, 0.035, 0.24, 0.015);
  block(-1.99, 0.65, 1.75, 0.045, 0.048, 0.02, 1.5);
  block(0, 0.37, 0, 2.78, 0.48, 2.29, 0.33, 0.18);
  block(0, 0.145, 0, 3.26, 0.25, 2.67, 0.81, 0.095);
  // Separate sloping keyboard and cable.
  block(-0.53, 0.13, 3.18, 5.18, 0.21, 1.72, 0.78, 0.073, 0.075);
  block(-0.53, 0.235, 3.18, 5, 0.052, 1.55, 0.12, 0.02, 0.075);
  for (let row = 0; row < 6; row++) {
    const z = 2.54 + row * 0.248;
    for (let col = 0; col < 20; col++) {
      if (row === 5 && col > 3 && col < 11) continue;
      if (row === 0 && [1, 6, 11, 16].includes(col)) continue;
      const space = row === 5 && col === 3;
      block(
        -2.86 + col * 0.245 + (space ? 0.86 : 0),
        0.291 + (3.2 - z) * 0.075,
        z,
        space ? 1.94 : 0.222,
        0.135,
        0.218,
        row === 0 || col === 0 || col === 14 ? 0.68 : 0.99,
        0.022,
        0.075
      );
    }
  }
  const cable = new T.CatmullRomCurve3(
    [
      [-1.84, 0.14, 2.41],
      [-2.35, 0.06, 1.92],
      [-2.82, 0.045, 1.15],
      [-2.73, 0.05, -1.81],
      [-1.62, 1, -2.4],
    ].map(([x, y, z]) => new T.Vector3(x, y, z))
  );
  add(new T.TubeGeometry(cable, 56, 0.026, 6), 0.72);
  const geometry = mergeGeometries(parts);
  parts.forEach((g) => g.dispose());
  return geometry;
}

export function mountTerminal(canvas: HTMLCanvasElement, display: HTMLElement) {
  const gl = canvas.getContext('webgl2', { alpha: true, antialias: false });
  if (!gl) return;
  const renderer = new T.WebGLRenderer({ canvas, context: gl, alpha: true, antialias: false });
  const scene = new T.Scene();
  const camera = new T.OrthographicCamera(-4, 4, 3, -3, 0.1, 60);
  camera.position.set(0.15, 2.12, 0);
  camera.rotation.x = -0.125;
  camera.translateZ(20);
  camera.updateMatrixWorld();
  const material = new T.ShaderMaterial({
    uniforms: { pitch: { value: 1 } },
    vertexShader: `
   attribute float tone;
   varying float reflectance;
   varying vec3 n;
   varying vec3 point;
   void main(){
    n=normalMatrix*normal;
    reflectance=tone;
    point=position;
    gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
   }`,
    fragmentShader: `
   uniform float pitch;
   varying float reflectance;
   varying vec3 n;
   varying vec3 point;
   float random(vec2 p){return fract(52.982*fract(dot(p,vec2(.06711056,.00583715))));}
   float bayer(vec2 p){
    vec2 b=mod(p,2.);
    return 2.*mod(b.x+b.y,2.)+b.y;
   }
   void main(){
    vec3 normal=normalize(n);
    vec3 light=normalize(vec3(3.6,5.3,5.7)-point);
    float key=max(0.,dot(normal,light));
    float rim=pow(1.-max(0.,normal.z),4.);
    float shade=.32+.085*normal.y+.047*point.y+.039*point.z+.446*key+.145*rim;
    float lum=clamp(reflectance*shade,.018,.986);
    vec2 p=floor(gl_FragCoord.xy/pitch);
    float screen=(16.*bayer(p)+4.*bayer(floor(p/2.))+bayer(floor(p/4.))+.5)/64.;
    float threshold=mix(screen,random(p),.18);
    float ink=step(threshold,lum);
    gl_FragColor=vec4(mix(vec3(.065,.066,.057),vec3(.937,.92,.85),ink),1.);
   }`,
  });
  const unit = new T.Mesh(workstation(), material);
  scene.add(unit);
  let last = -1;
  function draw(progress: number, force: boolean) {
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (!w || !h) return;
    const ratio = Math.min(devicePixelRatio, 2, 2560 / w);
    const width = Math.round(w * ratio),
      height = Math.round(h * ratio);
    if (canvas.width !== width || canvas.height !== height) {
      renderer.setSize(width, height, false);
      material.uniforms.pitch.value = Math.max(1, Math.round(width / 500));
      last = -1;
    }
    if (!force && progress === last) return;
    last = progress;
    unit.rotation.y = 0.08 + 0.79 * (1 - progress);
    renderer.render(scene, camera);
    // Map the HTML screen to the same three corners as the tube so the text stays sharp.
    function corner(x: number, y: number) {
      const p = new T.Vector3(x, y, 1.846).applyMatrix4(unit.matrixWorld).project(camera);
      return new T.Vector2(((1 + p.x) * w) / 2, ((1 - p.y) * h) / 2);
    }
    const o = corner(-1.865, 3.793);
    const right = corner(1.865, 3.793).sub(o).divideScalar(display.offsetWidth);
    const down = corner(-1.865, 1.087).sub(o).divideScalar(display.offsetHeight);
    display.style.transform =
      'matrix(' + [right.x, right.y, down.x, down.y, o.x, o.y].join(',') + ')';
  }
  return {
    draw,
    dispose() {
      unit.geometry.dispose();
      material.dispose();
      renderer.dispose();
      display.style.removeProperty('transform');
    },
  };
}
