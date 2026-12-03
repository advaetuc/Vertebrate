# Vertebrate 0.1.0 release checklist

Test the extracted ZIP on a clean Windows x64 machine and an Apple Silicon
Mac, including macOS 13 before claiming that deployment floor. Use a standard
user account and keep the downloaded archive's quarantine or origin metadata.
Record the archive SHA-256, OS build, app version, date and evidence for each
row. Use a dedicated Discord test channel and consented staged footage.

| # | App check | Pass condition | macOS | Windows |
|---|---|---|---|---|
| 1 | Offline startup | With networking disconnected, the app opens from the extracted copy and starts inference with the bundled weights. | Pending | Pending |
| 2 | Missing weights | In a disposable validation build with the weights absent, monitoring reports a local error. No download, retry loop or crash occurs. Re-sign the test copy where the OS requires it. | Pending | Pending |
| 3 | Camera permission | Deny camera access, confirm the app reports the issue, then grant permission and retry. The camera starts and the preview updates. | Pending | Pending |
| 4 | Location permission | Deny location, confirm monitoring still works, then grant it and verify a fix appears when available. | Pending | Pending |
| 5 | Staged fall | Present a consented staged fall clip to the camera. Verify confirmation, the case priority and a single Fall Log event. | Pending | Pending |
| 6 | H.264 clip | Verify fall video defaults off. Opt in, trigger a staged event and confirm the resulting clip is playable H.264 and at most 8,000,000 bytes. | Pending | Pending |
| 7 | Discord multipart | Configure the test channel, enable fall video and verify the receiver gets the MP4 attachment and can play it inline. | Pending | Pending |
| 8 | Fall Log and Clear log | Verify the saved event is visible. Cancel a clear, then confirm a clear and verify the dated backup appears under `logs/falls/cleared/`. | Pending | Pending |
| 9 | Clear video cache | Clear the cache after recording and upload end. Confirm cached clips are removed and the Fall Log remains readable. | Pending | Pending |
| 10 | QSettings persistence | Change alarm delay, motion preference and video opt-in. Relaunch and verify the selections persist for the same user. | Pending | Pending |
| 11 | Read-only install | Launch with a read-only app directory. Confirm logs, sounds and cache are writable under the user data root. | Pending | Pending |
| 12 | Clean shutdown | Close during monitoring. Confirm the process exits, releases the camera and allows monitoring after relaunch. | Pending | Pending |
| 13 | Upgrade and removal | Replace the app using the new ZIP, then remove the app files. Confirm the user data directory and saved Fall Log remain available. | Pending | Pending |
| 14 | Alarm | Trigger the configured alarm delay. Confirm audible playback, then silence it in the app and verify the event records the alarm. | Pending | Pending |

## Release gates

- Verify both ZIPs against `SHA256SUMS.txt` and run the bundle guard and frozen
  smoke test on each platform. Record unpacked and ZIP sizes, architecture,
  macOS usage descriptions and signature verification. Confirm the ZIPs
  contain `README-FIRST.txt` and the release apps contain no smoke executable.
- Complete the 14 manual rows on both platforms. Preserve test evidence with the
  archive hashes, and repeat affected checks after re-signing or repackaging.
- Before public binary distribution, publish the full corresponding source
  and include the required AGPL-3.0 notices for Ultralytics and its weights.
  Include the project's license, third-party notices and dependency license
  index. [Vertebrate third-party notices](../../THIRD_PARTY_NOTICES.md) ·
  [GNU AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html)
- For external macOS distribution, sign with Developer ID Application and the
  hardened runtime, notarize, staple the ticket and assess the final extracted
  app with Gatekeeper. [Apple notarization guide](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution)
- Before a wider Windows pilot, Authenticode-sign and timestamp the Windows
  release and verify its signature. [Microsoft SignTool guide](https://learn.microsoft.com/en-us/windows/win32/seccrypto/signtool)
- Regenerate the manifest from the final ZIPs after signing and notarization.
  Internal macOS demo builds use ad-hoc signing. The Windows demo target is unsigned.
