//! Content identities for files and directory manifests.

use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, serde::Serialize)]
pub enum InputKind {
    #[serde(rename = "file")]
    File,
    #[serde(rename = "file+sidecar")]
    FileSidecar,
    #[serde(rename = "dir")]
    Dir,
}

fn file_hash(path: &Path) -> Result<String, String> {
    let read_error = |e| format!("read {}: {e}", path.display());
    if !fs::metadata(path).map_err(read_error)?.is_file() {
        return Err(format!("input_not_regular: {}", path.display()));
    }
    let mut file = File::open(path).map_err(read_error)?;
    let mut digest = Sha256::new();
    std::io::copy(&mut file, &mut digest).map_err(read_error)?;
    Ok(format!("{:x}", digest.finalize()))
}

pub fn content_id(path: &Path, kind: InputKind) -> Result<String, String> {
    match kind {
        InputKind::File => file_hash(path),
        InputKind::FileSidecar => {
            let sidecar = crate::env::trace::meta_path_for(path);
            Ok(format!(
                "{:x}",
                Sha256::digest(format!(
                    "spotlab.inputref.v1\nfile\0{}\nsidecar\0{}\n",
                    file_hash(path)?,
                    file_hash(&sidecar)?
                ))
            ))
        }
        InputKind::Dir => {
            let mut files = BTreeMap::new();
            // A trailing slash or dot makes symlink_metadata follow the final symlink.
            let root: PathBuf = path.components().collect();
            collect(&root, &root, &mut files)?;
            let mut digest = Sha256::new();
            digest.update(b"spotlab.dirmanifest.v1\n");
            for (relative, hash) in files {
                digest.update(format!("{relative}\0{hash}\n"));
            }
            Ok(format!("{:x}", digest.finalize()))
        }
    }
}

fn collect(root: &Path, path: &Path, files: &mut BTreeMap<String, String>) -> Result<(), String> {
    let relative = path.strip_prefix(root).expect("walk stays under root");
    let invalid = || {
        format!(
            "input_not_regular: {}",
            if relative.as_os_str().is_empty() {
                path.display()
            } else {
                relative.display()
            }
        )
    };
    let name = relative.to_str().ok_or_else(invalid)?;
    let ty = fs::symlink_metadata(path)
        .map_err(|e| format!("stat {}: {e}", path.display()))?
        .file_type();
    if ty.is_dir() {
        let read_error = |e| format!("read directory {}: {e}", path.display());
        for entry in fs::read_dir(path).map_err(read_error)? {
            collect(root, &entry.map_err(read_error)?.path(), files)?;
        }
    } else if ty.is_file() && path != root {
        files.insert(
            name.replace(std::path::MAIN_SEPARATOR, "/"),
            file_hash(path)?,
        );
    } else {
        return Err(invalid());
    }
    Ok(())
}
