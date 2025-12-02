from PIL import Image, ImageShow
import math
import sys

# ---------------------------------------------------
# НАСТРОЙКИ
# ---------------------------------------------------
WIDTH = 720
HEIGHT = 720
MAX_RECURSION = 5

cube_specular = False       # зеркальность для кубов
sphere_specular = False     # зеркальность для сферы
refract_cube = False       # прозрачность для куба
refract_sphere = False      # прозрачность для сферы

wall_specular = {
    'back': False,
    'front': False,
    'right': False,
    'left': False,
    'up': False,
    'down': False
}

reflection_value = 0.9
diffuse_value = 0.9

two_lights = True
first_light_pos = (0.0, 0, 4.9)
second_light_pos = (-4.9, -4.9, 4.9)



# ----------------- Вспомогательные структуры -----------------
EPS = 1e-5

class Vec:
    __slots__ = ('x','y','z')
    def __init__(self,x=0.0,y=0.0,z=0.0):
        self.x=float(x); self.y=float(y); self.z=float(z)
    def __add__(self,o): return Vec(self.x+o.x, self.y+o.y, self.z+o.z)
    def __sub__(self,o): return Vec(self.x-o.x, self.y-o.y, self.z-o.z)
    def __mul__(self,o):
        if isinstance(o,Vec):   # cross
            return Vec(self.y*o.z - self.z*o.y,
                       self.z*o.x - self.x*o.z,
                       self.x*o.y - self.y*o.x)
        else: # scalar multiply
            return Vec(self.x*o, self.y*o, self.z*o)
    __rmul__ = __mul__
    def __truediv__(self,o): return Vec(self.x/o, self.y/o, self.z/o)
    def length(self): return math.sqrt(self.x*self.x + self.y*self.y + self.z*self.z)
    def norm(self):
        l=self.length()
        if l==0: return Vec(self.x,self.y,self.z)
        return self/ l
    def dot(self,o): return self.x*o.x + self.y*o.y + self.z*o.z
    def mulcomp(self,o): return Vec(self.x*o.x, self.y*o.y, self.z*o.z)
    def clamp01(self):
        return Vec(min(max(self.x,0.0),1.0), min(max(self.y,0.0),1.0), min(max(self.z,0.0),1.0))
    def to_rgb(self):
        c = self.clamp01()
        return (int(255*c.x), int(255*c.y), int(255*c.z))
    def copy(self): return Vec(self.x,self.y,self.z)
    def __repr__(self): return f"Vec({self.x:.3f},{self.y:.3f},{self.z:.3f})"


c_red = Vec(1,0,0)
c_green = Vec(0,1,0)
c_blue = Vec(0,0,1)
c_white = Vec(1,1,1)
c_yellow = Vec(1,1,0)
c_cian = Vec(0,1,1)
c_purple = Vec(1,0,1)
c_orange = Vec(1,0.5,0)

col_room_back = c_yellow
col_room_front = c_green
col_room_right = c_blue
col_room_left = c_red
col_room_up = c_white
col_room_down = c_white

col_cube1 = c_green
col_cube2 = c_yellow
col_sphere1 = c_purple
col_sphere2 = c_cian
col_sphere3 = c_orange

col_light1 = c_white
col_light2 = Vec(1,1,1)

class Ray:
    def __init__(self, start:Vec, end:Vec):
        self.start = Vec(start.x, start.y, start.z)
        self.direction = (end - start).norm()
    def reflect(self, hit_point:Vec, normal:Vec):
        d = self.direction
        rdir = d - normal*(2* d.dot(normal))
        return Ray(hit_point, hit_point + rdir)
    def refract(self, hit_point:Vec, normal:Vec, eta):
        # eta = n1/n2
        d = self.direction
        sclr = normal.dot(d)
        k = 1 - eta*eta*(1 - sclr*sclr)
        if k < 0:
            return None
        cos_theta = math.sqrt(max(0.0,k))
        # direction formula adapted from original C# (consistent sign)
        new_dir = (d*eta - normal*(cos_theta + eta*sclr)).norm()
        return Ray(hit_point, hit_point + new_dir)

# ----------------- Материалы и свет -----------------
class Material:
    def __init__(self, reflection=0.0, refraction=0.0, ambient=0.1, diffuse=0.8, environment=1.0, color=Vec(1,1,1)):
        self.reflection = reflection    #коэффициент отражения
        self.refraction = refraction    #коэффициент преломления
        self.ambient = ambient          #коэффициент преломления среды
        self.diffuse = diffuse          #коэффициент принятия фонового освещения
        self.environment = environment  #коэффициент принятия диффузного освещения
        self.color = color.copy()

class Light:
    def __init__(self, pos:Vec, color:Vec):
        self.pos = Vec(pos.x,pos.y,pos.z)
        self.color = Vec(color.x,color.y,color.z)
    def shade(self, hit_point:Vec, normal:Vec, obj_color:Vec, diffuse_coef:float):
        dir_vec = (self.pos - hit_point).norm()
        diff = diffuse_coef * max(normal.dot(dir_vec), 0.0)
        col = Vec(self.color.x*diff*obj_color.x,
                  self.color.y*diff*obj_color.y,
                  self.color.z*diff*obj_color.z)
        return col

# ----------------- Геометрия: Side, Figure, Sphere -----------------
class Tris:
    def __init__(self, host=None):
        self.host = host
        self.points = []  # indices into host.points
        self.color = Vec(0,0,0)  # used for drawing color -> material color
    def get_point(self, idx):
        return self.host.points[self.points[idx]]
    @staticmethod
    def normal_of(side):
        if len(side.points) < 3:
            return Vec(0,0,0)
        U = side.get_point(1) - side.get_point(0)
        V = side.get_point(len(side.points)-1) - side.get_point(0)
        n = U * V
        return n.norm()

class Figure:
    EPS = EPS
    def __init__(self):
        self.points = []
        self.sides = []
        self.figure_material = Material()
        self.is_room = False
        # materials for walls (room)
        self.back_wall_material = None
        self.front_wall_material = None
        self.left_wall_material = None
        self.right_wall_material = None
        self.up_wall_material = None
        self.down_wall_material = None
        self.wall_colors = {}  # per side drawing color

    def ray_intersects_triangle(self, r:Ray, p0:Vec, p1:Vec, p2:Vec):
        # Moller-Trumbore
        intersect_t = -1.0
        edge1 = p1 - p0
        edge2 = p2 - p0
        h = r.direction * edge2
        a = edge1.dot(h)
        if -Figure.EPS < a < Figure.EPS:
            return None
        f = 1.0 / a
        s = r.start - p0
        u = f * s.dot(h)
        if u < 0.0 or u > 1.0:
            return None
        q = s * edge1
        v = f * r.direction.dot(q)
        if v < 0.0 or u + v > 1.0:
            return None
        t = f * edge2.dot(q)
        if t > Figure.EPS:
            return t
        return None

    def figure_intersection(self, r:Ray):
        tmin = 0.0
        sd = None
        fm = -1
        # iterate sides
        for i, side in enumerate(self.sides):
            if len(side.points) == 3:
                t = self.ray_intersects_triangle(r, side.get_point(0), side.get_point(1), side.get_point(2))
                if t is not None and (tmin == 0.0 or t < tmin):
                    tmin = t
                    sd = side
                    fm = i
            elif len(side.points) == 4:
                t = self.ray_intersects_triangle(r, side.get_point(0), side.get_point(1), side.get_point(3))
                if t is not None and (tmin == 0.0 or t < tmin):
                    tmin = t
                    sd = side
                    fm = i
                t2 = self.ray_intersects_triangle(r, side.get_point(1), side.get_point(2), side.get_point(3))
                if t2 is not None and (tmin == 0.0 or t2 < tmin):
                    tmin = t2
                    sd = side
                    fm = i
        if tmin != 0.0:
            normal = Tris.normal_of(sd)
            # if room, choose wall material for this face
            if self.is_room:
                # map fm to specific wall material
                # We'll map sides in the order of creation in get_hexahedron below
                mapping = {0:'back',1:'front',2:'right',3:'left',4:'up',5:'down'}
                side_name = mapping.get(fm, None)
                if side_name == 'back' and self.back_wall_material is not None:
                    self.figure_material = Material(self.back_wall_material.reflection,
                                                   self.back_wall_material.refraction,
                                                   self.back_wall_material.ambient,
                                                   self.back_wall_material.diffuse,
                                                   self.back_wall_material.environment,
                                                   self.back_wall_material.color)
                elif side_name == 'front' and self.front_wall_material is not None:
                    self.figure_material = Material(self.front_wall_material.reflection,
                                                   self.front_wall_material.refraction,
                                                   self.front_wall_material.ambient,
                                                   self.front_wall_material.diffuse,
                                                   self.front_wall_material.environment,
                                                   self.front_wall_material.color)
                elif side_name == 'right' and self.right_wall_material is not None:
                    self.figure_material = Material(self.right_wall_material.reflection,
                                                   self.right_wall_material.refraction,
                                                   self.right_wall_material.ambient,
                                                   self.right_wall_material.diffuse,
                                                   self.right_wall_material.environment,
                                                   self.right_wall_material.color)
                elif side_name == 'left' and self.left_wall_material is not None:
                    self.figure_material = Material(self.left_wall_material.reflection,
                                                   self.left_wall_material.refraction,
                                                   self.left_wall_material.ambient,
                                                   self.left_wall_material.diffuse,
                                                   self.left_wall_material.environment,
                                                   self.left_wall_material.color)
                elif side_name == 'up' and self.up_wall_material is not None:
                    self.figure_material = Material(self.up_wall_material.reflection,
                                                   self.up_wall_material.refraction,
                                                   self.up_wall_material.ambient,
                                                   self.up_wall_material.diffuse,
                                                   self.up_wall_material.environment,
                                                   self.up_wall_material.color)
                elif side_name == 'down' and self.down_wall_material is not None:
                    self.figure_material = Material(self.down_wall_material.reflection,
                                                   self.down_wall_material.refraction,
                                                   self.down_wall_material.ambient,
                                                   self.down_wall_material.diffuse,
                                                   self.down_wall_material.environment,
                                                   self.down_wall_material.color)
            if hasattr(sd, 'color') and sd.color is not None:
                self.figure_material.color = sd.color.copy()
            return tmin, normal
        return None

    # Static factory: hexahedron (cube) centered at origin, size sz
    @staticmethod
    def get_hexahedron(sz, is_room = False):
        res = Figure()
        s = sz/2.0
        res.points = [
            Vec( s,  s,  s), #0
            Vec(-s,  s,  s), #1
            Vec(-s,  s, -s), #2
            Vec( s,  s, -s), #3
            Vec( s, -s,  s), #4
            Vec(-s, -s,  s), #5
            Vec(-s, -s, -s), #6
            Vec( s, -s, -s)  #7
        ]
        s0 = Tris(res); s0.points = [3, 2, 1, 0]; s0.color = col_room_back if is_room else None
        res.sides.append(s0)
        s1 = Tris(res); s1.points = [4, 5, 6, 7]; s1.color = col_room_front if is_room else None
        res.sides.append(s1)
        s2 = Tris(res); s2.points = [2, 6, 5, 1]; s2.color = col_room_right if is_room else None
        res.sides.append(s2)
        s3 = Tris(res); s3.points = [0, 4, 7, 3]; s3.color = col_room_left if is_room else None
        res.sides.append(s3)
        s4 = Tris(res); s4.points = [1, 5, 4, 0]; s4.color = col_room_up if is_room else None
        res.sides.append(s4)
        s5 = Tris(res); s5.points = [2, 3, 7, 6]; s5.color = col_room_down if is_room else None
        res.sides.append(s5)
        return res

class Sphere(Figure):
    def __init__(self, center:Vec, radius:float):
        super().__init__()
        self.center = Vec(center.x, center.y, center.z)
        self.radius = float(radius)
        self.drawing_color = Vec(0,0,0)

    @staticmethod
    def ray_sphere_intersection(r:Ray, center:Vec, radius:float):
        k = r.start - center
        b = k.dot(r.direction)
        c = k.dot(k) - radius*radius
        d = b*b - c
        if d < 0:
            return None
        sqrt_d = math.sqrt(d)
        t1 = -b + sqrt_d
        t2 = -b - sqrt_d
        t = min(t1, t2) if min(t1,t2) > Figure.EPS else max(t1,t2)
        if t > Figure.EPS:
            return t
        return None

    def figure_intersection(self, r:Ray):
        t = Sphere.ray_sphere_intersection(r, self.center, self.radius)
        if t is not None:
            normal = (r.start + r.direction * t) - self.center
            normal = normal.norm()
            # set color from drawing color if assigned
            if hasattr(self, 'drawing_color'):
                self.figure_material.color = self.drawing_color.copy()
            return t, normal
        return None

# ----------------- Scene build -----------------
def build_scene():
    scene = []
    lights = []

    # room cube
    room = Figure.get_hexahedron(10.0, True)
    room.is_room = True
    def wall_mat(is_specular, color_vec):
        if is_specular:
            return Material(reflection=reflection_value, refraction=0.0, ambient=0.0, diffuse=0.0, environment=1.0, color=color_vec)
        else:
            return Material(reflection=0.0, refraction=0.0, ambient=0.1, diffuse=diffuse_value, environment=1.0, color=color_vec)

    room.back_wall_material  = wall_mat(wall_specular.get('back', False), room.sides[5].color)
    room.front_wall_material = wall_mat(wall_specular.get('front', False), room.sides[4].color)
    room.right_wall_material = wall_mat(wall_specular.get('right', False), room.sides[2].color)
    room.left_wall_material  = wall_mat(wall_specular.get('left', False), room.sides[3].color)
    room.up_wall_material    = wall_mat(wall_specular.get('up', False),   room.sides[0].color)
    room.down_wall_material  = wall_mat(wall_specular.get('down', False), room.sides[1].color)

    scene.append(room)

    # lights

    l1 = Light(Vec(*first_light_pos), col_light1)
    lights.append(l1)
    if two_lights:
        l2 = Light(Vec(*second_light_pos), col_light2)
        lights.append(l2)

    # Cube A
    cube1 = Figure.get_hexahedron(3.2)
    for p in cube1.points:
        p.x += -0.5; p.y += -1.0; p.z += -3.5
    cube1.figure_material = Material(reflection=0.0, refraction=(reflection_value if refract_cube else 0.0),
                                    ambient=0.0 if refract_cube else 0.1,
                                    diffuse=0.0 if refract_cube else diffuse_value,
                                    environment=(1.03 if refract_cube else 1.0),
                                    color=col_cube1)
    scene.append(cube1)

    # Cube B
    cube2 = Figure.get_hexahedron(2.6)
    for p in cube2.points:
        p.x += -2.4; p.y += 2.0; p.z += -3.8
    cube2.figure_material = Material(reflection=(reflection_value if cube_specular else 0.0),
                                    refraction=0.0,
                                    ambient=(0.05 if cube_specular else 0.1),
                                    diffuse=(0.0 if cube_specular else diffuse_value),
                                    environment=1.0,
                                    color=col_cube2)
    scene.append(cube2)

    # Sphere 1
    s1 = Sphere(Vec(2.8, -2.5, 2.5), 2.0)
    s1.drawing_color = col_sphere1
    s1.figure_material = Material(reflection=(reflection_value if sphere_specular else 0.0),
                                  refraction=0.0,
                                  ambient=(0.0 if sphere_specular else 0.1),
                                  diffuse=(0.1 if sphere_specular else diffuse_value),
                                  environment=1.0,
                                  color=s1.drawing_color)
    scene.append(s1)

    # Sphere 2
    s2 = Sphere(Vec(-2.2, 1.6, -1.4), 1.2)
    s2.drawing_color = col_sphere2
    s2.figure_material = Material(reflection=0.0, refraction=0.0, ambient=0.1, diffuse=diffuse_value, environment=1.0, color=s2.drawing_color)
    scene.append(s2)

    # Sphere 3
    s3 = Sphere(Vec(2.5, 2.0, -3.4), 1.7)
    s3.drawing_color = col_sphere3
    s3.figure_material = Material(reflection=0.0,
                                  refraction=(reflection_value if refract_sphere else 0.0),
                                  ambient=(0.0 if refract_sphere else 0.1),
                                  diffuse=(0.0 if refract_sphere else diffuse_value),
                                  environment=(1.03 if refract_sphere else 1.0),
                                  color=s3.drawing_color)
    scene.append(s3)

    return scene, lights

# ----------------- Camera / pixel grid -----------------
def get_camera_frame(scene):
    # choose a face of the room (side 0 of first figure is 'top' in our construction)
    room = scene[0]
    # we'll take the first side (index 0) and compute its center and normal similar to C#
    up_left = room.sides[0].get_point(0)
    up_right = room.sides[0].get_point(1)
    down_right = room.sides[0].get_point(2)
    down_left = room.sides[0].get_point(3)

    normal = Tris.normal_of(room.sides[0])
    center = Vec((up_left.x+up_right.x+down_left.x+down_right.x)/4.0,
                 (up_left.y+up_right.y+down_left.y+down_right.y)/4.0,
                 (up_left.z+up_right.z+down_left.z+down_right.z)/4.0)
    focus = center + normal * 10.0

    # Use the four corner points as image plane corners
    return focus, up_left, up_right, down_left, down_right

# ----------------- Visibility (shadows) -----------------
def is_visible(scene, light_point:Vec, hit_point:Vec):
    max_t = (light_point - hit_point).length()
    r = Ray(hit_point, light_point)
    for fig in scene:
        res = fig.figure_intersection(r)
        if res is not None:
            t, n = res
            if t < max_t and t > Figure.EPS:
                return False
    return True

# ----------------- Ray tracer recursive -----------------
def ray_trace(scene, lights, r:Ray, depth, env):
    if depth <= 0:
        return Vec(0,0,0)
    t_closest = 0.0
    normal_at_hit = None
    material = Material()
    hit_fig = None

    for fig in scene:
        res = fig.figure_intersection(r)
        if res is not None:
            t, n = res
            if t < t_closest or t_closest == 0.0:
                t_closest = t
                normal_at_hit = n
                material = Material(fig.figure_material.reflection,
                                    fig.figure_material.refraction,
                                    fig.figure_material.ambient,
                                    fig.figure_material.diffuse,
                                    fig.figure_material.environment,
                                    fig.figure_material.color)
                hit_fig = fig
    if t_closest == 0.0:
        return Vec(0,0,0)  # background black

    # If ray points into object (dot>0), flip normal and mark refraction out
    refract_out = False
    if r.direction.dot(normal_at_hit) > 0:
        normal_at_hit = normal_at_hit * -1.0
        refract_out = True

    hit_point = r.start + r.direction * t_closest

    result_color = Vec(0,0,0)
    # local lights
    for l in lights:
        ambient = l.color * material.ambient
        ambient = ambient.mulcomp(material.color)
        result_color += ambient
        if is_visible(scene, l.pos, hit_point):
            result_color += l.shade(hit_point, normal_at_hit, material.color, material.diffuse)

    # reflection
    if material.reflection > 0.0:
        reflected_ray = r.reflect(hit_point, normal_at_hit)
        col_r = ray_trace(scene, lights, reflected_ray, depth - 1, env)
        result_color += col_r * material.reflection

    # refraction
    if material.refraction > 0.0:
        if refract_out:
            eta = material.environment
        else:
            eta = 1.0 / material.environment
        refracted = r.refract(hit_point, normal_at_hit, eta)
        if refracted is not None:
            col_refr = ray_trace(scene, lights, refracted, depth - 1, material.environment)
            result_color += col_refr * material.refraction

    return result_color

# ----------------- Render pipeline -----------------
def render():
    scene, lights = build_scene()
    focus, up_left, up_right, down_left, down_right = get_camera_frame(scene)

    width = WIDTH; height = HEIGHT
    # prepare pixel sampling just like C# get_pixels
    pixels = [[None for _ in range(height)] for _ in range(width)]
    color_pixels = [[(0,0,0) for _ in range(height)] for _ in range(width)]
    step_up = (up_right - up_left) * (1.0 / (width - 1))
    step_down = (down_right - down_left) * (1.0 / (width - 1))

    up = up_left.copy()
    down = down_left.copy()

    for i in range(width):
        # compute vertical step per pixel
        step_y = (up - down) * (1.0 / (height - 1))
        d = down.copy()
        for j in range(height):
            pixels[i][j] = d.copy()
            d = d + step_y
        up = up + step_up
        down = down + step_down

    # raytracing
    for i in range(width):
        for j in range(height):
            r = Ray(focus, pixels[i][j])
            # set start exactly at pixel point (as in C# they set r.start = pixels[i,j])
            r.start = pixels[i][j].copy()
            clr = ray_trace(scene, lights, r, MAX_RECURSION, 1.0)
            # normalize if >1
            if clr.x > 1.0 or clr.y > 1.0 or clr.z > 1.0:
                l = math.sqrt(clr.x*clr.x + clr.y*clr.y + clr.z*clr.z)
                if l != 0:
                    clr = clr / l
            color_pixels[i][j] = clr.to_rgb()
        if i%20==0:
            print("{}/{}".format(i, WIDTH))

    # create image and save
    img = Image.new('RGB', (width, height))
    pix = img.load()
    for x in range(width):
        for y in range(height):
            pix[x,y] = color_pixels[x][y]
    img.save("render720two_lights.png")
    print("Saved render.png")

if __name__ == "__main__":
    print("Rendering... \n"
          "Resolution: {} X {}\n"
          "Recursion={}".format(WIDTH, HEIGHT, MAX_RECURSION))
    render()