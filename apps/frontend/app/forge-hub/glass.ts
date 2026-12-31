// The canvas refracts the page-turn photograph behind the headline. Live type and navigation stay in the DOM.
const fragment = `#version 300 es
precision highp float;
uniform sampler2D pageTurn;
uniform vec2 size;
uniform float t,edge;
out vec4 result;
float noise(vec2 p){return fract(52.982*fract(dot(p,vec2(0.06711056,0.00583715))))-.5;}
vec3 photograph(vec2 p,float level){
 float w=size.x/size.y;
 // Frame the photograph in the clear right pane. The image moves more slowly than the glass.
 float aspect=float(textureSize(pageTurn,0).x)/float(textureSize(pageTurn,0).y);
 vec2 uv=(p-vec2(.811,.5))*vec2(w/aspect,1.)/max(1.,.40*w/aspect);
 uv=uv*(.96-.12*t)+vec2(.50,.50-.125*t);
 vec3 color=textureLod(pageTurn,uv,level).rgb;
 color=vec3(dot(color,vec3(.299,.587,.114)));
 return color*(.48+.52*smoothstep(.036,.19,p.y));
}
void main(){
 vec2 p=gl_FragCoord.xy/size;p.y=1.-p.y;
 float x=p.x,y=p.y;
 float n=noise(gl_FragCoord.xy);
 float d=edge-x;
 vec3 paper=vec3(.953,.936,.889),honey=vec3(1.,.98,.93);
 vec3 photo=photograph(p,0.);
 vec3 frost=photograph(p,6.6);
 vec3 face=mix(frost,paper,.89+.06*cos(y*4.-.65));
 face+=.026*sin(x*9.-y*5.)+.025;
 face-=.08*smoothstep(.5,.91,y-.40*x);
 face+=vec3(1.,.985,.94)*.036*exp(-18.*abs(y+0.44*x-.75));
 vec3 c=photo;
 if(d>0.){
 float s=1.-smoothstep(.0,.208,d);
 float g=1.-smoothstep(.005,.158,d);
 // Cylindrical flutes narrow toward the frosted interior.
 float u=(d+3.6*d*d)*32.;
 float v=fract(u);
 float a=2.*v-1.;
 float z=sqrt(max(.00001,1.-a*a));
 float slope=a/(.35+z);
 float ray=0.033*slope+0.011*a;
 vec2 lens=vec2(x+ray+.12*g,y+(y-.36)*(.09*g-.12*z));
 float blur=.45+4.9*(1.-g)+1.1*abs(a);
 vec3 through=photograph(lens,blur);
 vec3 spec=photograph(vec2(x+.16*slope,y+.011),4.);
 through=through*.84+spec*.21;
 through=mix(through,vec3(.08,.059,.04),.54*pow(1.-z,.90));
 through+=vec3(1.,.94,.77)*(.35*pow(v,11.)+.14*pow(1.-v,7.));
 through+=honey*.57*pow(max(0.,1.-abs(a-.75)),12.)*(.22+smoothstep(.52,.87,y));
 through+=.11*smoothstep(.66,.95,y)*z;
 through+=.16*exp(-6.*abs(.99-y-x*.52))*honey;
 through+=.19*pow(1.-abs(v-.08),50.);
 c=mix(face,through,sqrt(s));
 c=mix(c,face,.87*smoothstep(.038,.189,d));
 c+=.14*pow(1.-abs(a-.68),7.)*s;
 c+=.028*exp(-7.*d);
 }else{
 c*=1.-.38*exp(30.*d);
 c+=vec3(1.,.82,.56)*.065*exp(12.*d);
 }
 c+=.62*vec3(1.,.92,.73)*exp(-1700.*abs(d));
 c+=vec3(1.,.96,.90)*.44*exp(-950.*abs(d-.003));
 c+=.011*n;
 result=vec4(c,1.);
}`;

function glassSurface(canvas: HTMLCanvasElement, image: HTMLImageElement) {
  const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false });
  if (!gl || gl.isContextLost() || image.naturalWidth > gl.getParameter(gl.MAX_TEXTURE_SIZE))
    return;
  const program = gl.createProgram();
  if (!program) return;
  const vertex = `#version 300 es
 void main(){
   gl_Position=vec4(gl_VertexID==1?3.:-1., gl_VertexID==2?3.:-1., 0., 1.);
 }`;
  for (const source of [vertex, fragment]) {
    const shader = gl.createShader(source === vertex ? gl.VERTEX_SHADER : gl.FRAGMENT_SHADER);
    if (!shader) {
      gl.deleteProgram(program);
      return;
    }
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.deleteProgram(program);
    return;
  }
  gl.useProgram(program);
  const texture = gl.createTexture();
  const dispose = () => {
    gl.deleteTexture(texture);
    gl.useProgram(null);
    gl.deleteProgram(program);
  };
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, image);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  if (gl.getError() !== gl.NO_ERROR) {
    dispose();
    return;
  }
  const size = gl.getUniformLocation(program, 'size'),
    progress = gl.getUniformLocation(program, 't'),
    edge = gl.getUniformLocation(program, 'edge');
  return {
    draw(t: number, x: number) {
      const scale = Math.min(devicePixelRatio, 2, 3840 / innerWidth);
      const width = Math.round(innerWidth * scale),
        height = Math.round(innerHeight * scale);
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      gl.viewport(0, 0, width, height);
      gl.uniform2f(size, width, height);
      gl.uniform1f(progress, t);
      gl.uniform1f(edge, x);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
    dispose,
  };
}

const clamp = (value: number) => Math.min(1, Math.max(0, value));
function ease(value: number) {
  const x = clamp(value);
  return x * x * (3 - 2 * x);
}

export function mountGlass(panel: HTMLElement) {
  const canvas = panel.querySelector<HTMLCanvasElement>('.fluidGlass')!;
  const image = panel.querySelector('img')!;
  let surface: ReturnType<typeof glassSurface>;
  let position = -1;
  function render() {
    const t = position;
    const x = 0.631 + 0.23 * ease(t);
    if (surface) surface.draw(t, x);
    else panel.style.setProperty('--glass-offset', (x - 1) * 100 + '%');
  }
  function seek(next: number) {
    const t = clamp(next);
    if (position === t) return;
    position = t;
    render();
  }
  function ready() {
    surface?.dispose();
    surface = image.naturalWidth ? glassSurface(canvas, image) : undefined;
    panel.toggleAttribute('data-glass', !!surface);
    render();
  }
  function lost(event: Event) {
    event.preventDefault();
    surface = undefined;
    panel.removeAttribute('data-glass');
    render();
  }
  const events = new AbortController();
  const { signal } = events;
  canvas.addEventListener('webglcontextlost', lost, { signal });
  canvas.addEventListener('webglcontextrestored', ready, { signal });
  image.addEventListener('load', ready, { signal });
  window.addEventListener('resize', render, { signal });
  seek(0);
  if (image.complete) ready();
  return {
    seek,
    dispose() {
      events.abort();
      surface?.dispose();
      panel.removeAttribute('data-glass');
    },
  };
}
