//! Encryption of the keys the owner enters in the settings app (AES-256-GCM).
//!
//! The encryption key is derived from the bot token, which lives in the environment and never in the
//! database: a copy of `system.db` alone does not reveal the keys. A new bot token makes the stored
//! keys unreadable, they have to be entered again.

use anyhow::{Result, anyhow};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use ring::aead::{AES_256_GCM, Aad, LessSafeKey, NONCE_LEN, Nonce, UnboundKey};
use ring::rand::{SecureRandom, SystemRandom};

pub struct Vault(LessSafeKey);

impl Vault {
    pub fn new(master: &str) -> Result<Self> {
        let master = ring::hmac::Key::new(ring::hmac::HMAC_SHA256, master.as_bytes());
        let derived = ring::hmac::sign(&master, b"ebbi mcp keys v1");
        let key = UnboundKey::new(&AES_256_GCM, derived.as_ref()).map_err(|_| anyhow!("encryption key setup failed"))?;
        Ok(Self(LessSafeKey::new(key)))
    }

    /// `context` is not secret but must be the same in `open`: a value cannot be moved to another record.
    pub fn seal(&self, text: &str, context: &str) -> Result<String> {
        let mut nonce = [0u8; NONCE_LEN];
        SystemRandom::new().fill(&mut nonce).map_err(|_| anyhow!("no random numbers"))?;
        let mut data = text.as_bytes().to_vec();
        self.0
            .seal_in_place_append_tag(Nonce::assume_unique_for_key(nonce), Aad::from(context.as_bytes()), &mut data)
            .map_err(|_| anyhow!("encryption failed"))?;
        Ok(STANDARD.encode([nonce.as_slice(), data.as_slice()].concat()))
    }

    pub fn open(&self, sealed: &str, context: &str) -> Option<String> {
        let raw = STANDARD.decode(sealed).ok()?;
        let (nonce, data) = raw.split_at_checked(NONCE_LEN)?;
        let mut data = data.to_vec();
        let nonce = Nonce::try_assume_unique_for_key(nonce).ok()?;
        let plain = self.0.open_in_place(nonce, Aad::from(context.as_bytes()), &mut data).ok()?;
        String::from_utf8(plain.to_vec()).ok()
    }
}
