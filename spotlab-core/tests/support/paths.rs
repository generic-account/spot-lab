use std::path::{Path, PathBuf};
use std::process::Command;

pub fn repo_root(manifest_dir: &str) -> PathBuf {
    std::env::var_os("SPOTLAB_ROOT")
        .filter(|root| !root.is_empty())
        .map(PathBuf::from)
        .map(absolute)
        .unwrap_or_else(|| Path::new(manifest_dir).parent().unwrap().to_path_buf())
}

pub fn data_dir(repo: &Path) -> PathBuf {
    if let Some(data) = std::env::var_os("SPOTLAB_DATA") {
        return absolute(PathBuf::from(data));
    }
    if let Some(root) = std::env::var_os("SPOTLAB_DATA_ROOT").filter(|root| !root.is_empty()) {
        return absolute(PathBuf::from(root).join("data"));
    }
    let local = repo.join("data");
    if local.is_dir() {
        return local;
    }
    let Ok(output) = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
        .output()
    else {
        return local;
    };
    if !output.status.success() {
        return local;
    }
    let Ok(common_dir) = std::str::from_utf8(&output.stdout) else {
        return local;
    };
    let common_dir = Path::new(common_dir.trim_end_matches(['\r', '\n']));
    match common_dir.parent().filter(|_| common_dir.is_absolute()) {
        Some(main) => main.join("data"),
        None => local,
    }
}

fn absolute(path: PathBuf) -> PathBuf {
    std::path::absolute(&path).unwrap_or(path)
}
