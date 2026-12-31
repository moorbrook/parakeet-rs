# Notarized distribution (deferred)

Local builds sign with the self-signed `Parakeet Local Dev` keychain identity (`scripts/make-app.sh`, ADR-0035). Public distribution without Gatekeeper warnings requires a paid Apple Developer account ($99/yr) and a `Developer ID Application` certificate — deferred for this single-user app.

`scripts/make-app.sh` already enables hardened runtime + `entitlements.plist` when `PARAKEET_SIGN_ID="Developer ID Application: ..."` is set.

## One-time setup (when distributing publicly)

1. Enroll in Apple Developer Program and install a **Developer ID Application** certificate (not `Apple Development`) into the login keychain; back up the private key.
2. Store an app-specific password profile in the keychain:
   ```bash
   xcrun notarytool store-credentials Parakeet \
     --apple-id "you@example.com" --team-id YOURTEAMID
   xcrun notarytool history --keychain-profile Parakeet
   ```
3. Keep `PARAKEET_SIGN_ID` and `PARAKEET_NOTARY_PROFILE` in a gitignored `.env` file (never committed).

## Notarize, staple, and verify

```bash
PARAKEET_SIGN_ID="Developer ID Application: ..." scripts/make-app.sh
ditto -c -k --keepParent target/release/bundle/osx/Parakeet.app build/notarize.zip
xcrun notarytool submit build/notarize.zip --keychain-profile Parakeet --wait
xcrun stapler staple target/release/bundle/osx/Parakeet.app
spctl --assess --type execute --verbose=2 target/release/bundle/osx/Parakeet.app
```
