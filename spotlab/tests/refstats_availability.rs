use std::process::Command;

#[test]
fn refstats_availability_reproduces() {
    let tmp = std::env::temp_dir().join(format!("spotlab-refstats-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let stats = tmp.join("stats.json");
    let run = Command::new(env!("CARGO_BIN_EXE_spotlab-refstats"))
        .current_dir(&tmp)
        .args(["--availability", "--out"])
        .arg(&stats)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(String::from_utf8_lossy(&run.stdout).contains("Empirical comparison unavailable"));
    let fresh = std::fs::read_to_string(stats).unwrap();
    std::fs::remove_dir_all(tmp).unwrap();
    assert_eq!(fresh, include_str!("fixtures/refstats_availability.json"));
}
