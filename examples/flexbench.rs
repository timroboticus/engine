use engine::mujoco_rs::prelude::*;
use std::sync::Arc;
use std::time::Instant;

fn xml(n: usize, count: usize, eq: bool, selfc: &str, hz: f64, solver: &str) -> String {
    let spacing = 0.7 / (count - 1) as f64;
    let mut cloths = String::new();
    for i in 0..n {
        let x = (i % 5) as f64 * 0.9 - 1.8;
        let y = (i / 5) as f64 * 0.9 - 0.4;
        let mode = std::env::var("MODE").unwrap_or("eq".into());
        let (edge, elast) = match mode.as_str() {
            "eq" => ("<edge equality=\"true\"/>", ""),
            "eqbend" => ("<edge equality=\"true\"/>", "<elasticity young=\"3e5\" poisson=\"0.2\" thickness=\"0.0008\" elastic2d=\"bend\"/>"),
            "both" => ("", "<elasticity young=\"3e5\" poisson=\"0.2\" thickness=\"0.0008\" elastic2d=\"both\"/>"),
            _ => ("<edge stiffness=\"300\" damping=\"0.01\"/>", ""),
        };
        cloths += &format!(
            r#"<flexcomp name="c{i}" type="grid" count="{count} {count} 1" spacing="{spacing} {spacing} {spacing}" pos="{x} {y} 0.9" radius="0.004" dim="2" mass="0.15">
  <contact condim="3" solref="0.005 1" solimp="0.95 0.99 0.0001" selfcollide="{selfc}" friction="0.6"/>
  {edge}
  {elast}
</flexcomp>"#);
    }
    format!(r#"<mujoco><option timestep="{}" integrator="{}" cone="elliptic" solver="{solver}"/>
<worldbody><geom type="plane" size="5 5 .1"/>
<geom type="box" pos="0 0 0.25" size="2.5 0.3 0.25"/>
{cloths}</worldbody></mujoco>"#, 1.0 / hz, std::env::var("INT").unwrap_or("implicitfast".into()))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = args[1].parse().unwrap();
    let count: usize = args[2].parse().unwrap();
    let eq = args[3] == "eq";
    let selfc = &args[4];
    let hz: f64 = args[5].parse().unwrap();
    let solver = args.get(6).map(|s| s.as_str()).unwrap_or("Newton");
    let model = Arc::new(MjModel::from_xml_string(&xml(n, count, eq, selfc, hz, solver)).unwrap());
    let mut data = MjData::new(model.clone());
    let steps = hz as usize;
    for sec in 0..4 {
        let t = Instant::now();
        for _ in 0..steps { data.step(); }
        let e = t.elapsed().as_secs_f64();
        let v = data.flexvert_xpos();
        let minz = v.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
        let maxz = v.iter().map(|p| p[2]).fold(f64::NEG_INFINITY, f64::max);
        let speed: f64 = data.qvel().iter().map(|v| v.abs()).fold(0.0, f64::max);
        println!("n={n} count={count} eq={eq} self={selfc} hz={hz} sec {sec}: {:.0} ms per sim s, ncon {} nefc {} z {minz:.3}..{maxz:.3} maxv {speed:.3}", e*1e3, data.ffi().ncon, data.ffi().nefc);
    }
}
