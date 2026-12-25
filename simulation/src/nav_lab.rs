//! Private line protocol for a single planar cart, with no match, teams or rule engine.
use crate::{config, physics::PhysicsWorld, Wall};
use rapier3d::na as nalgebra;
use rapier3d::prelude::*;
use serde::Deserialize;
use serde_json::json;
use std::io::{self, BufRead, Write};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Start {
    start: [f64; 2],
    walls: Vec<[f64; 5]>,
    movers: Vec<[f64; 2]>,
}
pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut lines = io::stdin().lock().lines();
    let init: Start = serde_json::from_str(&lines.next().ok_or("no scenario")??)?;
    let mut arena = config().maps.remove("rmuc2027").unwrap();
    // Use the field frame for this isolated flat copy. The loader has rotated the public walls.
    arena.terrain.clear();
    arena.floor_slope_deg = 0.;
    arena.bases.clear();
    arena.outposts.clear();
    arena.obstacles = init
        .walls
        .into_iter()
        .map(|[x, y, w, h, rotation]| Wall {
            x: x - w / 2.,
            y: y - h / 2.,
            w,
            h,
            rotation,
            bottom: 0.,
            height: 1.,
            kind: "partition".into(),
            id: String::new(),
            source_page: 0,
        })
        .collect();
    let mut world = PhysicsWorld::new(&arena, &[], &Default::default());
    let cart = world.bodies.insert(
        RigidBodyBuilder::dynamic()
            .translation(vector![init.start[0], init.start[1], 0.4])
            .enabled_translations(true, true, false)
            .lock_rotations()
            .ccd_enabled(true)
            .can_sleep(false),
    );
    world.colliders.insert_with_parent(
        ColliderBuilder::ball(0.27).mass(8.).friction(0.),
        cart,
        &mut world.bodies,
    );
    let mut movers = Vec::new();
    for [x, y] in init.movers {
        let h = world
            .bodies
            .insert(RigidBodyBuilder::kinematic_velocity_based().translation(vector![x, y, 0.4]));
        world.colliders.insert_with_parent(
            ColliderBuilder::ball(0.31).friction(0.),
            h,
            &mut world.bodies,
        );
        movers.push(h);
    }
    println!("{}", json!({"tick":0,"xy":init.start}));
    io::stdout().flush()?;
    for (t, line) in lines.enumerate() {
        let commands: Vec<[f64; 2]> = serde_json::from_str(&line?)?;
        if commands.len() != 1 + movers.len() {
            return Err("wrong number of bodies".into());
        }
        for (i, ([x, y], h)) in commands
            .into_iter()
            .zip(std::iter::once(cart).chain(movers.iter().copied()))
            .enumerate()
        {
            if x.hypot(y) > if i == 0 { 1.600001 } else { 0.600001 } {
                return Err("speed limit".into());
            }
            world.bodies[h].set_linvel(vector![x, y, 0.], true);
        }
        for sub in 0..6 {
            world.step(&arena, &mut [], &[], &[], (t * 6 + sub) as f64 / 120.);
        }
        let p = world.bodies[cart].translation();
        if !(0.25..=27.75).contains(&p.x) || !(0.25..=14.75).contains(&p.y) {
            return Err("out of bounds".into());
        }
        println!("{}", json!({"tick":t+1,"xy":[p.x,p.y]}));
        io::stdout().flush()?;
    }
    Ok(())
}
