import pygame
import pymunk

# Configuración de Pygame
pygame.init()
disp_h = 800
disp_w = 600
display = pygame.display.set_mode((disp_w,disp_h))
clock = pygame.time.Clock()

# Configuración de Pymunk
space = pymunk.Space()
space.gravity = (100,-500)

FPS = 60

# Body y shape de la pelota
body = pymunk.Body()
body.position = (250,600)
shape = pymunk.Circle(body, 20) 
shape.density = 1 # Con la densidad, y a través del radio, pymunk calcula la masa
shape.elasticity = 1
space.add(body,shape)

body2 = pymunk.Body()
body2.position = (300,200)
shape2 = pymunk.Circle(body2, 20) 
shape2.density = 1 # Con la densidad, y a través del radio, pymunk calcula la masa
shape2.elasticity = 1
space.add(body2,shape2)

body3 = pymunk.Body()
body3.position = (350,700)
shape3 = pymunk.Circle(body3, 20) 
shape3.density = 1 # Con la densidad, y a través del radio, pymunk calcula la masa
shape3.elasticity = 1
space.add(body3,shape3)

# Body y shape del suelo
segment_body = pymunk.Body(body_type=pymunk.Body.STATIC)
segment_shape = pymunk.Segment(segment_body, (0,0),(disp_w,0),5)
segment_shape.elasticity = 1
space.add(segment_body, segment_shape)

segment_body2 = pymunk.Body(body_type=pymunk.Body.STATIC)
segment_shape2 = pymunk.Segment(segment_body2, (0,disp_h),(disp_w,disp_h),5)
segment_shape2.elasticity = 1
space.add(segment_body2, segment_shape2)

segment_body3 = pymunk.Body(body_type=pymunk.Body.STATIC)
segment_shape3 = pymunk.Segment(segment_body3, (0,0),(0,disp_h),5)
segment_shape3.elasticity = 1
space.add(segment_body3, segment_shape3)

segment_body4 = pymunk.Body(body_type=pymunk.Body.STATIC)
segment_shape4 = pymunk.Segment(segment_body4, (disp_w,0),(disp_w,disp_h),5)
segment_shape4.elasticity = 1
space.add(segment_body4, segment_shape4)

running = True
while running:
  
  for event in pygame.event.get():
    if event.type == pygame.QUIT:
      running = False
  
  display.fill ((255,255,255))
  pygame.draw.circle(display, (255,0,0), (int(body.position.x), disp_h - int(body.position.y)), int(shape.radius))
  pygame.draw.circle(display, (0,255,0), (int(body2.position.x), disp_h - int(body2.position.y)), int(shape2.radius))
  pygame.draw.circle(display, (255,0,255), (int(body3.position.x), disp_h - int(body3.position.y)), int(shape3.radius))
  pygame.draw.line(display, (0,0,255),(0,disp_h-5),(disp_w,disp_h-5),9) #el ancho del segmento dibujado no coincide con el ancho del segmento en pymunk
  pygame.draw.line(display, (0,0,255),(0,4),(disp_w,4),9)
  pygame.draw.line(display, (0,0,255),(4,0),(4,disp_h),9)
  pygame.draw.line(display, (0,0,255),(disp_w-5,0),(disp_w-5,disp_h),9)
  pygame.display.flip()
  clock.tick(FPS)

  space.step(1/FPS)

pygame.quit()
