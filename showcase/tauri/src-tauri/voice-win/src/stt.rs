// Speech to text on this PC with OpenAI Whisper (whisper.cpp through whisper-rs), in place of Parakeet, so that
// Arabic, Moroccan Darija and the other ~100 Whisper languages are understood, not only the 25 European ones.
// The model is one ggml file (voicemodel.mjs downloads it). The language comes from the panel's "Speak in"
// picker ({"cmd":"lang","id":"ar-SA"}): "auto" lets Whisper detect it on each take.

use std::path::Path;
use std::sync::Mutex;
use std::thread;
use std::time::Instant;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState};

pub const MODEL_FILE: &str = "ggml-large-v3-turbo-q5_0.bin";

/// The language takes are read in: a Whisper code ("ar", "fr", …) or "auto".
pub static LANG: Mutex<String> = Mutex::new(String::new());

/// "ar-SA" → "ar", "auto"/"" → "auto".
pub fn whisper_lang(id: &str) -> String {
    let base = id.split(['-', '_']).next().unwrap_or("").trim().to_lowercase();
    if base.is_empty() || base == "auto" { "auto".to_owned() } else { base }
}

pub fn set_lang(id: &str) {
    *LANG.lock().unwrap() = whisper_lang(id);
}

pub fn model_present(dir: &Path) -> bool {
    dir.join(MODEL_FILE).is_file()
}

pub struct Asr {
    // The context must outlive its state.
    _ctx: WhisperContext,
    state: WhisperState,
    threads: i32,
}

impl Asr {
    pub fn load(dir: &Path) -> Result<Asr, String> {
        let threads = thread::available_parallelism().map(|n| n.get() / 2).unwrap_or(2).clamp(1, 8) as i32;
        let t0 = Instant::now();
        let file = dir.join(MODEL_FILE);
        let path = file.to_str().ok_or("model path is not valid text")?;
        let ctx = WhisperContext::new_with_params(path, WhisperContextParameters::default()).map_err(|e| e.to_string())?;
        let state = ctx.create_state().map_err(|e| e.to_string())?;
        let mut asr = Asr { _ctx: ctx, state, threads };
        // A short warm-up run, so the first real request doesn't pay for the setup.
        let _ = asr.transcribe(&vec![0.0; crate::RATE as usize]);
        crate::log(&format!("whisper ready in {:.1}s ({threads} threads)", t0.elapsed().as_secs_f64()));
        Ok(asr)
    }

    pub fn transcribe(&mut self, audio: &[f32]) -> Result<String, String> {
        let lang = { let l = LANG.lock().unwrap().clone(); if l.is_empty() { "auto".to_owned() } else { l } };
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_language(Some(&lang));
        params.set_n_threads(self.threads);
        params.set_translate(false);
        params.set_no_context(true);
        params.set_suppress_blank(true);
        params.set_suppress_nst(true);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        self.state.full(params, audio).map_err(|e| e.to_string())?;
        let mut text = String::new();
        for i in 0..self.state.full_n_segments() {
            if let Some(seg) = self.state.get_segment(i) {
                if let Ok(t) = seg.to_str_lossy() {
                    text.push_str(&t);
                    text.push(' ');
                }
            }
        }
        Ok(clean(&text))
    }
}

/// Whisper's stock lines for silence or noise, which aren't speech.
fn clean(text: &str) -> String {
    let t = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let bare = t.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase();
    const NOISE: [&str; 5] = ["blank_audio", "music", "silence", "اشترك في القناة", "ترجمة نانسي قنقر"];
    if bare.is_empty() || NOISE.contains(&bare.as_str()) || (t.starts_with('[') && t.ends_with(']')) || (t.starts_with('(') && t.ends_with(')')) {
        return String::new();
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locales_become_whisper_codes() {
        assert_eq!(whisper_lang("ar-SA"), "ar");
        assert_eq!(whisper_lang("ar-MA"), "ar");
        assert_eq!(whisper_lang("auto"), "auto");
        assert_eq!(whisper_lang(""), "auto");
        assert_eq!(whisper_lang("fr-FR"), "fr");
    }

    #[test]
    fn silence_lines_are_dropped() {
        assert_eq!(clean(" [BLANK_AUDIO] "), "");
        assert_eq!(clean("(music)"), "");
        assert_eq!(clean("Thank you."), "Thank you.");
        assert_eq!(clean("  كيداير   لاباس "), "كيداير لاباس");
    }
}
