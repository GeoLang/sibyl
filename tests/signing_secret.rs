use std::process::Command;

#[test]
fn a_blank_or_short_secret_stops_the_process() {
    for (secret, refusal) in [
        ("", "PLATFORM_JWT_SECRET is empty or only whitespace"),
        ("   ", "PLATFORM_JWT_SECRET is empty or only whitespace"),
        (
            "too-short",
            "PLATFORM_JWT_SECRET is 9 bytes, need at least 32",
        ),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_sibyl"))
            .env("PLATFORM_JWT_SECRET", secret)
            .env("SIBYL_ALLOW_UNAUTHENTICATED", "1")
            // sibyl exits on this value if the secret is accepted
            .env("SIBYL_PORT", "not-a-port")
            .output()
            .unwrap();
        assert!(!output.status.success());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains(refusal), "{stderr}");
    }
}
