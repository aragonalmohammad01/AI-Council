# Security review

Reviewed on 2026-12-14 before publication.

## Repository and data handling

The advertised remote contained one commit on main, beginning 21ec224, containing the MIT license. The local project previously had an unborn master branch and an index containing application code and 15 live reports and logs. The local main branch now tracks origin/main and retains the remote license. The report files were removed from the index and retained on disk. A copy of the previous Swedish README is in the ignored reports directory.

The archives contain prompts, model output, session IDs, usage, costs and third-party document text. Two local report files matched home-directory path patterns. Raw archives are unsuitable for automatic publication even after credential redaction.

## Checks and findings

- Examined the worktree, index, advertised remote history and all 7,102 local Git objects present after fetching, including unreachable blobs. Compared the configured OpenRouter and Exa key values without printing them and scanned for provider tokens, credential assignments, embedded URL credentials and private keys. Both current keys were confined to the ignored environment file. No current key matched any Git object.
- The initial object scan produced 21 candidate blobs. All 21 matched installed dependency files under the virtual environment by Git blob hash (allowing Git line-ending normalization), including bytecode, SDK fields, URL examples and license identifiers. None belonged to the remote commit. Private report blobs and other unreachable objects may remain in the local object database. Do not distribute the working directory or its .git directory as an archive.
- Checked source and session files for bearer tokens, JWTs, email-like strings and home-directory paths. URL test data also matched the email pattern. The sample environment file has empty values. The previous index contained no environment file.
- Inspected provider boundaries. The OpenRouter and Exa clients use fixed HTTPS origins with ambient proxy settings and automatic redirects disabled. The public-document reader checks resolved addresses, pins connections and validates redirect targets. Tests exercise blocked destinations, timeout handling, citation validation and spending controls. Model output and fetched passages remain untrusted.
- Checked the 30 pinned PyPI package versions using OSV querybatch. No advisory was returned for those exact versions on the review date. The installed environment passed pip check. These checks do not establish package provenance or detect undisclosed vulnerabilities.
- The public suite passed 206 tests in the isolated publication checkout. The private replay subset passed 148 tests locally, and the complete local suite passed 354 tests. No tests failed or were skipped in these final runs. Archive-dependent tests require private local data. No paid model calls or Exa searches were needed.

## Commit safeguards

Ignore rules cover environment variants, common private-key containers, session and report directories, logs, caches and build outputs. The pre-commit hook scans staged blob contents, including configured local credentials when available, and rejects private paths even if force-added. Enable it per clone as described in the README. Findings print the filename and rule only.

Git hooks are local and can be bypassed. Unknown secret formats, credentials embedded in compressed data, and personal details without a recognizable pattern require manual review. This review covers the available Git objects and advertised remote refs. Hosting account settings, inaccessible forks, backups and previously deleted remote objects are outside its scope.
