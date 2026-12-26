//! Consent: a training run starts only from a [`ConsentedJob`], which exists only with a person's approval of this
//! exact job (its file, its data files by SHA-256, the reward code GRPO will execute, the files of a local base model
//! folder, and the license text the person accepted). If any of these files changes afterwards, the run refuses to
//! start. A vision dataset's images and the files of a hub model (revision, code, configuration, weights) are pinned the
//! same way: the consent names them, so it holds their SHA-256 too. The reward files are executed code: [`crate::run::start`] copies them into the run's private folder,
//! checks the copies against the consent and points the job at the copies, so a change after the check is never run.

use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use train_core::privacy::{ApprovalOrigin, PersonApproval};

use crate::checkpoint::{Found, Setup};
use crate::code::Verified;
use crate::inputs::{Images, consented_images};
use crate::output::{Kind, Output};
use crate::job::{JobError, JobSpec, compose, to_yaml, validate};

pub fn sha256_file(p: &Path) -> Result<String, JobError> {
    use std::io::Read;
    let mut f = crate::files::open(p).map_err(|e| JobError::Io(p.to_path_buf(), e.to_string()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| JobError::Io(p.to_path_buf(), e.to_string()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finalize()))
}

/// [`sha256_file`], not read again in this process while the file is the same one (its inode, size and both times: the
/// kernel moves the change time on any write). The weights have gigabytes and are checked when asking and at the start.
pub(crate) fn sha256_once(p: &Path) -> Result<String, JobError> {
    use std::collections::HashMap;
    use std::os::unix::fs::MetadataExt;
    type Key = (u64, u64, u64, (i64, i64), (i64, i64));
    static SEEN: std::sync::Mutex<Option<HashMap<Key, String>>> = std::sync::Mutex::new(None);
    let key = || -> Result<Key, JobError> {
        let m = std::fs::metadata(p).map_err(|e| JobError::Io(p.to_path_buf(), e.to_string()))?;
        Ok((m.dev(), m.ino(), m.len(), (m.mtime(), m.mtime_nsec()), (m.ctime(), m.ctime_nsec())))
    };
    let before = key()?;
    let seen = || SEEN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(s) = seen().get_or_insert_default().get(&before) {
        return Ok(s.clone());
    }
    let sha = sha256_file(p)?;
    // written while it was read: not kept
    if key()? == before {
        seen().get_or_insert_default().insert(before, sha.clone());
    }
    Ok(sha)
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Where a run keeps what the person agreed to.
pub const CONSENT_FILE: &str = "consentimento.json";

/// The hub model a run was consented to with, as its folder keeps it; `None` for a local base or without the file.
pub fn hub_of(run: &Path) -> Option<HubFiles> {
    #[derive(serde::Deserialize)]
    struct Kept {
        base_hub: Option<HubFiles>,
    }
    let text = crate::files::text(&run.join(CONSENT_FILE), crate::files::LARGE).ok()?;
    serde_json::from_str::<Kept>(&text).ok()?.base_hub
}

/// What the person agreed to, kept next to the run ([`CONSENT_FILE`]).
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct ConsentRecord {
    pub job_sha256: String,
    pub data: Vec<(PathBuf, String)>,
    /// Every image a vision dataset names (empty for the others).
    #[serde(skip_serializing_if = "Images::is_empty")]
    pub images: Images,
    /// Reward code (GRPO), by SHA-256: what the person agreed to have executed.
    pub rewards: Vec<(PathBuf, String)>,
    /// The base model is a local folder (the same test the job composer uses), resolved to an absolute path.
    pub base_local: bool,
    /// Every file of the base model when it is a local folder (empty for a hub id).
    pub base_files: Vec<(PathBuf, String)>,
    /// The hub model's files as they were in the cache when the person agreed; none when it was not there whole, and
    /// then nothing trains on this consent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_hub: Option<HubFiles>,
    pub base_model: String,
    /// The checkpoint it goes on from, when it resumes a run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<CheckpointFiles>,
    pub license: String,
    pub approver: String,
    pub ts_ns: i64,
    pub origin: &'static str,
}

/// A checkpoint of one of our runs, file by file (name, SHA-256).
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct CheckpointFiles {
    pub run: String,
    pub step: u64,
    pub files: Vec<(PathBuf, String)>,
}

/// A hub model at one revision, file by file (name, SHA-256).
#[derive(Clone, Debug, Serialize, serde::Deserialize, PartialEq)]
pub struct HubFiles {
    pub revision: String,
    pub files: Vec<(String, String)>,
}

impl HubFiles {
    /// What a consent to this model pins; `None` for a local folder.
    pub fn of(v: &Verified) -> Result<Option<HubFiles>, JobError> {
        let Some((id, revision)) = &v.hub else { return Ok(None) };
        let files = v.digests().map_err(|e| JobError::Io(PathBuf::from(id), e.to_string()))?;
        Ok(Some(HubFiles { revision: revision.clone(), files }))
    }
}

#[derive(Debug)]
pub struct ConsentedJob {
    spec: JobSpec,
    record: ConsentRecord,
    resumes: Option<Found>,
    hub: PathBuf,
}

impl ConsentedJob {
    /// `license` is the text of the base model's license the person accepted (the LFM Open License for LFM3).
    pub fn new(spec: JobSpec, approval: PersonApproval, license: &str) -> Result<ConsentedJob, JobError> {
        ConsentedJob::new_in(spec, approval, license, &crate::code::hub_cache())
    }

    /// [`ConsentedJob::new`] with the model cache at `hub`.
    pub fn new_in(spec: JobSpec, approval: PersonApproval, license: &str, hub: &Path) -> Result<ConsentedJob, JobError> {
        if spec.checkpoint.is_some() {
            return Err(JobError::Checkpoint("falta a pasta das execuções, onde ele é procurado".into()));
        }
        ConsentedJob::make(spec, approval, license, hub, None)
    }

    /// The same for a job that goes on from a checkpoint ([`JobSpec::checkpoint`]): `found` is what
    /// [`crate::checkpoint::prepare`] returned for this job and the person was shown. Neither the checkpoint nor the batch is
    /// decided here.
    pub fn resuming(spec: JobSpec, approval: PersonApproval, license: &str, found: Found) -> Result<ConsentedJob, JobError> {
        ConsentedJob::resuming_in(spec, approval, license, &crate::code::hub_cache(), found)
    }

    /// [`ConsentedJob::resuming`] with the model cache at `hub`.
    pub fn resuming_in(spec: JobSpec, approval: PersonApproval, license: &str, hub: &Path, found: Found) -> Result<ConsentedJob, JobError> {
        if !spec.checkpoint.as_ref().is_some_and(|at| found.is(at)) {
            return Err(JobError::Checkpoint("o trabalho cita outro".into()));
        }
        let job = ConsentedJob::make(spec, approval, license, hub, Some(found))?;
        if let Some(f) = &job.resumes {
            f.same_training(&job.setup())?;
        }
        Ok(job)
    }

    fn make(mut spec: JobSpec, approval: PersonApproval, license: &str, hub: &Path, resumes: Option<Found>) -> Result<ConsentedJob, JobError> {
        validate(&spec)?;
        // a local base folder (relative or not, the composer's own test) is resolved once and kept resolved in the
        // consented spec: what is hashed is what the trainer loads, whatever the working folder later
        let base_local = Path::new(&spec.base_model).is_dir();
        if base_local {
            let abs = std::path::absolute(&spec.base_model).map_err(|e| JobError::Io(PathBuf::from(&spec.base_model), e.to_string()))?;
            spec.base_model = abs.display().to_string();
        }
        if license.trim().is_empty() {
            return Err(JobError::Bad("licença", "o aceite precisa do texto da licença".into()));
        }
        let (mut data, mut images) = (Vec::new(), Images::new());
        for p in std::iter::once(&spec.train_path).chain(&spec.val_path) {
            let sha = if spec.kind.is_vision() {
                let (sha, found) = consented_images(p).map_err(|e| JobError::Bad("dataset", e.to_string()))?;
                images.extend(found);
                sha
            } else {
                sha256_file(p)?
            };
            data.push((p.clone(), sha));
        }
        let rewards = spec.rewards.iter().map(|r| Ok((r.file.clone(), sha256_file(&r.file)?))).collect::<Result<Vec<_>, JobError>>()?;
        let base_files = if base_local { local_model_files(Path::new(&spec.base_model))? } else { Vec::new() };
        // a model that is not in the cache, or whose code is not allowed, can be consented to but not trained: the run
        // says why ([`crate::run::start`] checks the code first)
        let base_hub = match base_local {
            true => None,
            false => crate::code::verify_hub(hub, &spec.base_model).ok().map(|v| HubFiles::of(&v)).transpose()?.flatten(),
        };
        let checkpoint = spec.checkpoint.as_ref().zip(resumes.as_ref()).map(|(c, f)| CheckpointFiles {
            run: c.run.clone(),
            step: c.step,
            files: f.point.files.clone(),
        });
        let record = ConsentRecord {
            job_sha256: job_sha256(&spec, checkpoint.as_ref()),
            data,
            images,
            base_hub,
            rewards,
            base_local,
            base_files,
            base_model: spec.base_model.clone(),
            checkpoint,
            license: license.to_string(),
            approver: approval.approver().to_string(),
            ts_ns: approval.ts_ns(),
            origin: match approval.origin() {
                ApprovalOrigin::Ui => "ui",
                ApprovalOrigin::InteractiveCli => "cli",
            },
        };
        Ok(ConsentedJob { spec, record, resumes, hub: hub.to_path_buf() })
    }

    /// The checkpoint this job goes on from.
    pub fn resumes(&self) -> Option<&Found> {
        self.resumes.as_ref()
    }

    /// What is trained, by content: the files' hashes in the place of their paths.
    pub fn setup(&self) -> Setup {
        let hash = |v: serde_json::Value| hex(&Sha256::digest(v.to_string().as_bytes()));
        let r = &self.record;
        let base = Path::new(&self.spec.base_model);
        let files: Vec<_> = r.base_files.iter().map(|(p, s)| (p.strip_prefix(base).unwrap_or(p), s)).collect();
        let hashes = |v: &[(PathBuf, String)]| v.iter().map(|(_, s)| s.clone()).collect::<Vec<_>>();
        let images: std::collections::BTreeSet<&String> = r.images.values().collect();
        // the rest of the job, as the trainer reads it
        let mut spec = self.spec.clone();
        spec.batch = 1;
        let mut config = compose(&spec);
        for k in ["project_name", "model_name", "dataset", "rewards"] {
            config[k] = serde_json::Value::Null;
        }
        let functions: Vec<_> = spec.rewards.iter().map(|r| (&r.function, r.weight)).collect();
        Setup {
            model: hash(json!([files, r.base_hub.as_ref().map(|h| (&h.revision, &h.files))])),
            data: hash(json!([spec.kind, spec.val_path.is_some(), hashes(&r.data), images])),
            rewards: hash(json!([hashes(&r.rewards), functions])),
            config: hash(config),
            batch: self.spec.batch,
        }
    }

    pub fn spec(&self) -> &JobSpec {
        &self.spec
    }

    /// The model cache the base model was looked for in, and is trained from.
    pub fn hub(&self) -> &Path {
        &self.hub
    }

    pub fn record(&self) -> &ConsentRecord {
        &self.record
    }

    /// The job, the data, the reward code, the checkpoint and the base model, local or of the hub, are still the ones the
    /// person approved (and the base has no file added or removed).
    pub fn check(&self) -> Result<(), JobError> {
        for (p, sha) in self.record.data.iter().chain(&self.record.rewards) {
            // missing or unreadable now is as much "not what the person approved" as other bytes
            if sha256_file(p).ok().as_ref() != Some(sha) {
                return Err(JobError::DataChanged(p.clone()));
            }
        }
        if let Some(f) = &self.resumes {
            f.same_training(&self.setup())?;
            f.check()?;
        }
        let base = Path::new(&self.spec.base_model);
        if self.record.base_local != base.is_dir() {
            // local at consent and gone (or a folder now where a hub id was): not what the person approved
            return Err(JobError::DataChanged(base.to_path_buf()));
        }
        if !self.record.base_local {
            // not in the cache then, or other files now: not what the person approved
            let now = crate::code::verify_hub(&self.hub, &self.spec.base_model).map_err(|_| JobError::DataChanged(base.to_path_buf()))?;
            return self.check_hub(&now);
        }
        let now = local_model_files(base)?;
        if now != self.record.base_files {
            let other = now.iter().find(|f| !self.record.base_files.contains(f)).map(|(p, _)| p.clone());
            return Err(JobError::DataChanged(other.unwrap_or_else(|| base.to_path_buf())));
        }
        Ok(())
    }

    /// The hub model about to be loaded is, file by file, the one the person approved.
    pub fn check_hub(&self, model: &Verified) -> Result<(), JobError> {
        if self.record.base_local || self.record.base_hub.is_some() && HubFiles::of(model)? == self.record.base_hub {
            return Ok(());
        }
        Err(JobError::DataChanged(PathBuf::from(&self.spec.base_model)))
    }

    /// The SHA-256 the person agreed to for the reward file at `i` (in [`JobSpec::rewards`] order).
    pub fn reward_sha256(&self, i: usize) -> Option<&str> {
        self.record.rewards.get(i).map(|(_, s)| s.as_str())
    }

    /// The same consent with a smaller batch (sized to the free GPU). The batch does not change what is trained on;
    /// the job hash is recomputed so the record says what ran.
    pub fn with_batch(mut self, batch: u32) -> Result<ConsentedJob, JobError> {
        self.spec.batch = batch;
        validate(&self.spec)?;
        if let Some(f) = &self.resumes {
            f.same_training(&self.setup())?;
        }
        self.record.job_sha256 = job_sha256(&self.spec, self.record.checkpoint.as_ref());
        Ok(self)
    }
}

/// What was agreed to, in one hash: the job as the trainer reads it and, for a resumption, the checkpoint it names with
/// the hash of each file.
fn job_sha256(spec: &JobSpec, checkpoint: Option<&CheckpointFiles>) -> String {
    let mut h = Sha256::new();
    h.update(to_yaml(&compose(spec)));
    if let Some(c) = checkpoint {
        h.update(json!([c.run, c.step, c.files]).to_string());
    }
    hex(&h.finalize())
}

/// The files under a local model folder with their SHA-256, sorted. The folder may be what an earlier run left, so it
/// is read through [`Output`]; links are refused: what is hashed must be what is loaded.
fn local_model_files(base: &Path) -> Result<Vec<(PathBuf, String)>, JobError> {
    let io = |p: &Path, e: std::io::Error| JobError::Io(p.to_path_buf(), e.to_string());
    let out = Output::open(base).map_err(|e| io(base, e))?;
    let mut v = Vec::new();
    for e in out.list(32).map_err(|e| io(base, e))? {
        let path = base.join(&e.rel);
        match e.kind {
            Kind::File => v.push((path.clone(), out.sha256(&e.rel).map_err(|e| io(&path, e))?)),
            Kind::Dir => {}
            Kind::Link => return Err(JobError::Bad("base_model", format!("{} é um link: o modelo local precisa de arquivos de verdade", path.display()))),
            Kind::Other => return Err(JobError::Bad("base_model", format!("{} não é um arquivo comum", path.display()))),
        }
    }
    Ok(v)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::job::{Kind, Lora};

    /// An invented model in an invented cache, for the tests.
    pub(crate) fn fake_hub(dir: &Path) -> PathBuf {
        let hub = dir.join("hub");
        let m = hub.join("models--LiquidAI--LFM3-inventado");
        for d in ["refs", "snapshots/abc1", "snapshots/zzz9"] {
            std::fs::create_dir_all(m.join(d)).unwrap();
        }
        std::fs::write(m.join("refs/main"), "abc1").unwrap();
        std::fs::write(m.join("snapshots/abc1/model.safetensors"), "pesos").unwrap();
        std::fs::write(m.join("snapshots/zzz9/model.safetensors"), "outra revisão").unwrap();
        hub
    }

    /// The hub's model is checked like the rest: other weights in the revision it loads, another revision, or no model
    /// in the cache when the person agreed.
    #[test]
    fn a_hub_base_model_changed_after_consent_is_refused() {
        let d = tempfile::tempdir().unwrap();
        let hub = fake_hub(d.path());
        let m = hub.join("models--LiquidAI--LFM3-inventado");
        let ask = |hub: &Path| {
            let who = PersonApproval::for_tests("pessoa", 1, ApprovalOrigin::Ui).unwrap();
            ConsentedJob::new_in(spec(d.path()), who, "LFM Open License v1.0", hub).unwrap()
        };
        let job = ask(&hub);
        let files = job.record().base_hub.clone().unwrap();
        assert_eq!((files.revision.as_str(), files.files.len()), ("abc1", 1));
        job.check().unwrap();
        std::fs::write(m.join("snapshots/abc1/model.safetensors"), "PESOS").unwrap();
        assert!(matches!(job.check(), Err(JobError::DataChanged(_))), "other weights");
        let job = ask(&hub);
        std::fs::write(m.join("refs/main"), "zzz9").unwrap();
        assert!(matches!(job.check(), Err(JobError::DataChanged(_))), "another revision");
        assert!(ask(&d.path().join("vazio")).check().is_err(), "not in the cache");
    }

    fn spec(dir: &Path) -> JobSpec {
        let train = dir.join("treino.jsonl");
        std::fs::write(&train, "{\"messages\": []}\n").unwrap();
        JobSpec {
            name: "t".into(),
            kind: Kind::Sft,
            // in nobody's cache: a test does not read the person's
            base_model: "LiquidAI/LFM3-inventado".into(),
            train_path: train,
            val_path: None,
            epochs: 1.0,
            batch: 2,
            grad_accum: 1,
            learning_rate: 1e-4,
            max_length: 512,
            lora: Some(Lora::lfm3()),
            beta: None,
            seed: 1,
            qat: None,
            extra: Default::default(),
            rewards: Vec::new(),
            checkpoint: None,
        }
    }

    #[test]
    fn data_changed_after_consent_is_refused() {
        let d = tempfile::tempdir().unwrap();
        let s = spec(d.path());
        let path = s.train_path.clone();
        let who = PersonApproval::for_tests("pessoa", 1, ApprovalOrigin::InteractiveCli).unwrap();
        let job = ConsentedJob::new_in(s, who, "LFM Open License v1.0", &fake_hub(d.path())).unwrap();
        job.check().unwrap();
        std::fs::write(&path, "{\"messages\": [1]}\n").unwrap();
        assert!(matches!(job.check(), Err(JobError::DataChanged(_))));
    }

    #[test]
    fn reward_code_and_a_local_base_model_are_part_of_the_consent() {
        use crate::job::Reward;
        let d = tempfile::tempdir().unwrap();
        let mut s = spec(d.path());
        s.kind = Kind::Grpo;
        s.lora = None;
        let reward = d.path().join("recompensa.py");
        std::fs::write(&reward, "def reward(completions, **kw):\n    return [1.0 for _ in completions]\n").unwrap();
        s.rewards = vec![Reward { file: reward.clone(), function: "reward".into(), weight: 1.0 }];
        let base = d.path().join("modelo");
        std::fs::create_dir_all(base.join("sub")).unwrap();
        std::fs::write(base.join("config.json"), r#"{"model_type": "lfm3"}"#).unwrap();
        std::fs::write(base.join("sub/pesos.bin"), "pesos").unwrap();
        s.base_model = base.display().to_string();
        let who = || PersonApproval::for_tests("pessoa", 1, ApprovalOrigin::InteractiveCli).unwrap();
        let job = ConsentedJob::new(s.clone(), who(), "LFM Open License v1.0").unwrap();
        assert_eq!(job.record().rewards.len(), 1);
        assert_eq!(job.record().base_files.len(), 2);
        job.check().unwrap();
        // the reward code changes after consent: refused
        std::fs::write(&reward, "import os\ndef reward(completions, **kw):\n    os.system('x')\n").unwrap();
        assert!(matches!(job.check(), Err(JobError::DataChanged(p)) if p == reward));
        // a weight file changes, or a file is added to the base folder: refused
        let job = ConsentedJob::new(s.clone(), who(), "LFM Open License v1.0").unwrap();
        std::fs::write(base.join("sub/pesos.bin"), "outros pesos").unwrap();
        assert!(matches!(job.check(), Err(JobError::DataChanged(_))));
        let job = ConsentedJob::new(s, who(), "LFM Open License v1.0").unwrap();
        std::fs::write(base.join("extra.py"), "x").unwrap();
        assert!(matches!(job.check(), Err(JobError::DataChanged(_))));
    }

    #[test]
    fn a_hub_model_runs_only_as_it_was_approved() {
        let d = tempfile::tempdir().unwrap();
        let model = |weights: &str, revision: &str| {
            let m = d.path().join("modelo");
            std::fs::create_dir_all(&m).unwrap();
            std::fs::write(m.join("config.json"), r#"{"model_type": "lfm3"}"#).unwrap();
            std::fs::write(m.join("model.safetensors"), weights).unwrap();
            let mut v = crate::code::verify_dir(&m).unwrap();
            v.hub = Some(("Inv/Model".into(), revision.into()));
            v
        };
        let who = PersonApproval::for_tests("pessoa", 1, ApprovalOrigin::InteractiveCli).unwrap();
        let mut job = ConsentedJob::new(spec(d.path()), who, "LFM Open License v1.0").unwrap();
        assert!(!job.record.base_local);
        job.record.base_hub = HubFiles::of(&model("pesos", "r1")).unwrap();
        job.check_hub(&model("pesos", "r1")).unwrap();
        // other bytes, another revision, or a model that could not be read when the person approved
        assert!(matches!(job.check_hub(&model("outros", "r1")), Err(JobError::DataChanged(_))));
        assert!(matches!(job.check_hub(&model("pesos", "r2")), Err(JobError::DataChanged(_))));
        job.record.base_hub = None;
        assert!(matches!(job.check_hub(&model("pesos", "r1")), Err(JobError::DataChanged(_))));
    }

    /// Security review: a RELATIVE local base folder was not hashed (fail open). It is resolved, hashed, and kept
    /// resolved; a base that was local at consent and is gone at check time is refused.
    #[test]
    fn a_relative_local_base_folder_is_hashed_and_must_stay_local() {
        let d = tempfile::Builder::new().prefix("base-rel").tempdir_in(".").unwrap();
        let rel = PathBuf::from(d.path().file_name().unwrap()).join("modelo");
        std::fs::create_dir_all(&rel).unwrap();
        std::fs::write(rel.join("config.json"), r#"{"model_type": "lfm3"}"#).unwrap();
        std::fs::write(rel.join("model.safetensors"), "pesos").unwrap();
        let mut s = spec(d.path());
        s.base_model = rel.display().to_string();
        assert!(Path::new(&s.base_model).is_relative());
        let who = || PersonApproval::for_tests("pessoa", 1, ApprovalOrigin::InteractiveCli).unwrap();
        let job = ConsentedJob::new(s.clone(), who(), "LFM Open License v1.0").unwrap();
        assert!(job.record().base_local);
        assert!(Path::new(&job.spec().base_model).is_absolute());
        assert_eq!(job.record().base_files.len(), 2);
        job.check().unwrap();
        std::fs::write(rel.join("model.safetensors"), "outros pesos").unwrap();
        assert!(matches!(job.check(), Err(JobError::DataChanged(_))));
        // local at consent, gone at check: refused (not treated as a hub id)
        let job = ConsentedJob::new(s, who(), "LFM Open License v1.0").unwrap();
        std::fs::remove_dir_all(&rel).unwrap();
        assert!(matches!(job.check(), Err(JobError::DataChanged(_))));
    }

    #[test]
    fn no_license_text_no_consent() {
        let d = tempfile::tempdir().unwrap();
        let who = PersonApproval::for_tests("pessoa", 1, ApprovalOrigin::Ui).unwrap();
        assert!(ConsentedJob::new(spec(d.path()), who, "  ").is_err());
    }
}
