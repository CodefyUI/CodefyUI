# Changelog

All notable changes to CodefyUI are recorded here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

**Why this file exists.** Release notes previously lived only in the annotated
git tag, which `release-build.yml` copies into the GitHub release body. That is
fine for reading a published release and useless for the question that actually
matters between releases: *what has landed on `main` that nobody has yet?* Eight
commits — including three plugin-sandbox security fixes — sat unreleased before
this file was added, with nothing in the repository saying so.

The `Unreleased` section is the answer to that question. `.github/RELEASING.md`
step 1 is to promote it.

**Versions before this file.** Their notes were written as tag annotations and
were never in the repository. Rather than reconstruct them here from commit
history — which would produce a different document than the one users actually
received — each links to the release it was published as.

## [Unreleased]

### Added

- **95 new built-in nodes, 159 to 254, so that common tensor code no longer needs a PythonScript node.** Tensor Operations grows from 15 to 97. Arithmetic and reductions: Subtract, Divide, Power, Maximum, Minimum, Remainder, MathFunction (22 functions), Sqrt, Exp, Log, Abs, Clamp, Sum, Max, Min, Prod, Std, Var, Any, All, LogSumExp, CumSum, CumProd, Argmin, Compare, Where, LogicalOp, IsFinite, NanToNum, LogSoftmax. Shape, indexing and creation: Slice, Select, IndexSelect, Gather, Scatter, Transpose, MoveDim, Expand, Repeat, Flip, Roll, Pad, Tril, Triu, Unflatten, Cast, ToDevice, Detach, Clone, Sort, TopK, Unique, NonZero, Bincount, Arange, Linspace, RandomTensor, TensorLike, OneHot. Linear algebra and distances: Dot, Outer, Cross, Kron, Einsum, Tensordot, Norm, Trace, Diagonal, Inverse, Determinant, MatrixRank, Solve, SVD, QR, Cholesky, Eigh, Cdist, PairwiseDistance, PairedCosineSimilarity, LpNormalize, Interpolate, FFT. Layers: Conv3d, ConvTranspose1d, MaxPool1d, AvgPool1d, MaxPool3d, AdaptiveAvgPool1d, AdaptiveMaxPool2d, Dropout2d, PixelShuffle, RMSNorm, RNN, Identity; the layers also work inside a SequentialModel and the Layers Editor. Each node is tested against the direct torch call, has a Chinese description, and runs in an exported script. A bad param gives a message that names the param, and a singular matrix or a refused Einsum equation gives a sentence with the shapes involved. One node may create at most 4 GB: RandomTensor, OneHot, Bincount, Repeat, Pad, Outer and Cdist refuse a larger result with a message that gives the size asked for, and Kron refuses a result of more than 50 million values. Arange with dtype int64 needs whole numbers for start, end and step, and Divide with floor or trunc rounding refuses the smallest integer of a dtype divided by -1, whose quotient does not fit in that dtype. Solve takes B as one vector or a batch of vectors, as torch does, and its least_squares mode uses the SVD-based gelsd driver, on the CPU when the tensors are on a GPU, so a rank-deficient A gets the minimum-norm answer on every device.

- **ClassificationMetrics.** Precision, recall and F1 with macro, micro or weighted averaging, a per-class table and a confusion matrix. The numbers match scikit-learn.

- **Node search finds a node by what people call it.** Every built-in node has search aliases: the torch name it wraps (`torch.cat`, `nn.Linear`, `F.relu`), common short forms (`bn`, `fc`, `xent`) and the Chinese term. A query of several words matches when every word does (`conv 2d`, `batch norm`). Initials and a subsequence of the name's words work (`bn2d` finds BatchNorm2d). One or two typos still find the node (`convlution`), and never rank above a real match. A result found through an alias shows that alias after the name, also when the alias was matched through a typo. A qualified query such as `torch.add` ranks its own alias above the same word from another library. An empty result offers up to three "Did you mean" names, and none for a query with no letter or digit. Plugin nodes can declare `KEYWORDS` too; node definitions carry them as an optional `keywords` list.

- **Learning paths give the examples an order.** Four paths ("First steps", "Neural networks from the ground up", "Sequences and attention", "How models are trained and evaluated"), with 20 lessons in English and Traditional Chinese, live in `examples/learning_paths.json` and are served by `GET /api/examples/learning-paths`. The file is schema-checked on every read: a broken file yields an empty list and a logged warning, not an error. Every lesson was checked by running its example; 14 statements that a run did not bear out were rewritten.

- **The Template Gallery has a Learn view, also reachable from the Welcome screen and the empty canvas.** It lists each path with its progress ("2 of 5") and the path's lessons in order. Each lesson shows what you will learn, try-this experiments to tick off, and self-check questions with the answer behind a click. Opening a lesson opens its example in a new tab, and the lesson card stays at the top of the sidebar Templates tab with "Mark as done" and "Next lesson". The last lesson's card says "Path complete" once every lesson of the path is done. Progress is kept in this browser only.

- **Failed nodes now explain themselves in plain language.** When a node fails with one of the common beginner errors (wrong `in_features`, a missing Flatten, channel or size mismatches, float class labels, a label outside the number of classes, an embedding index past the vocabulary, device or dtype mismatches, out of memory, a NaN loss, a missing input, file or package, a refused script import), the Execution Log shows "What this means" and "What to try" under the raw error, with the actual numbers filled in. The node card's error tooltip shows the same explanation. The raw error stays as it was. Errors that match none of the known error messages get no explanation. A match is made from the error text and the failing node's type: a float tensor where whole numbers are needed is explained as a label problem only in a loss or training node, and as a dtype mismatch elsewhere; the number of classes is filled in only when the node's inputs show it for certain; and an error about a NaN gradient, as opposed to a NaN loss, gets no explanation. An explanation the editor cannot fill in with its numbers is not shown, and the older one-line error text is kept for it. An explanation belongs to the tab whose run produced it. The node error payload carries the classification as a new optional `hint: {id, values}` field, which older clients ignore.

- **TrainingLoop now tells you when the loss stops being a number.** The first time the loop sees the training loss become NaN or infinite, the run shows one warning naming the epoch (and the batch, when it is known), the last finite loss and the learning rate, and saying that training may be unstable. The Execution Log explains underneath what it means and what to try. Training is not stopped and its results are unchanged. The check only looks at loss values the loop already reads, so it costs no extra time. The warning also arrives as a `run_warning` event of kind `loss_not_finite`.

- **The Copilot gains three teaching skills.** Each is a built-in Agent Skill: `tutor` teaches instead of doing (it asks what the student knows, explains the graph through its tensor shapes, gives a hint before the answer, proposes one experiment at a time and does not edit unless asked), `explain-graph` gives a faithful walkthrough of the open graph at the depth asked for, with each shape's source, and `debug-with-me` works through a failed or badly training run with the student, from the real error to the smallest fix and a confirming re-run, with a table of classic beginner failures. Pick one with `/` in the Copilot's message box.

- **Two new docs pages: Learning with CodefyUI and Teaching with CodefyUI.** Both are in English and Traditional Chinese. The first is a student's first hour: install, tour, first graph, first trained model, reading an error, asking the Copilot to teach. The second covers running a class: a shared instance or one install per student, the teaching plugins, handing out graphs and projects through git, a lab node in `mods/`, the Copilot on a local model so no student data leaves the room, and a 90-minute lab plan.

- **A test now counts re-renders on a 300-node graph.** `src/perf/renderCounts.test.tsx` counts canvas, node-card and edge re-renders on a 300-node graph. It covers dragging, selecting, editing a param, streamed status and progress, a log stream, and pan and zoom, and fails the suite if an action that touches one node starts re-rendering many.

### Changed

- **More options on the training nodes.** Activation goes from 12 to 20 functions (LogSoftmax, Softplus, Softsign, Hardtanh, Hardsigmoid, ReLU6, LogSigmoid, Tanhshrink), with a `dim` param for Softmax and LogSoftmax. Loss adds HingeEmbeddingLoss and PoissonNLLLoss, and `delta` for HuberLoss. Loss no longer offers MarginRankingLoss and CosineEmbeddingLoss: both take three tensors, and TrainingLoop, which calls a loss with an output and a target, failed on them at the first batch. Loss now offers eleven losses. A saved graph that selects one of the two stops at the Loss node with a message that says so. Optimizer adds Adamax and Adadelta. LRScheduler adds LinearLR and PolynomialLR. A new param defaults to torch's value and shows only under the option that takes it.

- **A refused run says what to do, in the interface language.** The refusals a student meets (too many runs at once, a run already going in this tab, a project switch in progress, the server shutting down, an empty canvas) now carry a code and are worded on the client in English or Traditional Chinese. The concurrency refusal used to tell the user to raise `CODEFYUI_RUN_INTERACTIVE_MAX_CONCURRENT`; it now says to wait for a run to finish or stop one, and names the setting last for whoever runs the server.

- **Examples and presets have Chinese titles.** In the Chinese interface the Template Gallery, the sidebar's Templates tab, the Welcome screen, the lesson list and the palette show a Chinese title for each of the 125 bundled examples and the 3 presets, with the English name beside it or in the tooltip. Search finds an example by either. The English name stays the handle everywhere it is one: the tab that opens, saved graphs, folders, `run_graph.py` and the docs.

- **Graph and example errors from the server are worded in the interface language.** A graph that is not found, an empty, over-long, reserved or taken name, a graph saved by a newer version, and an example that is missing or unreadable now carry a code beside the English `detail`, and the editor words them in English or Traditional Chinese. A refused save shows the reason ("Give the graph a name, then save it.") where it used to show `Save failed: Bad Request`. `POST /api/runs` sends the same refusal codes as the canvas socket.

- **The Chinese interface reads as Chinese.** The interface strings, node descriptions, example descriptions, lessons and the two learning pages were edited line by line: English words left inside Chinese sentences (run, tensor, batch, Inspector) are translated, while names the user types or looks for (node and param names, epoch) stay in English, one term is used for one thing (張量, 批次, 損失, 最佳化器, 活化函數, 連接埠), Mainland terms and dashes are gone, and stiff sentences are reworded. The canvas controls (zoom, fit view, lock) and 17 param descriptions that had no Chinese now have it. A test fails when a component writes English prose straight into the page instead of through the string tables. English strings were edited for the same plainness where they had a concrete defect.

- **The plugin catalog shows the Copilot under its own name.** The `graph-copilot` entry is now "Copilot — General Agent", with the description from its manifest and its current list of providers.

- **The editor loads about a quarter less before it is usable.** Only English and the active language's tables are fetched at startup. Chinese loads on demand, and a Chinese session waits for it before the first paint, so it never flashes English. The language picked last wins even when an earlier pick finishes loading later. If a language cannot be loaded, the editor stays in the language it was showing and the saved choice is left as it was. The Template Gallery, Pack Center, Plugin Center, Node Detail, Custom Nodes, Git diff, preset, visualization, shortcuts and guide-tour dialogs are each loaded the first time they open, and are prefetched in idle time a few seconds after startup. Before the editor is interactive, the browser now transfers 426 kB gzip instead of 566 kB, and the entry chunk is 392 kB instead of 490 kB.

- **KaTeX fonts ship as woff2 only.** Every supported browser already used woff2, so the woff and ttf copies (about 830 kB) are no longer in the build.

- **The canvas no longer re-renders on every run log line.** FlowCanvas, the segment bubbles and the note context-menu hook each subscribed to the whole active tab, so every log line or metric a run appended re-rendered the canvas and made React Flow diff its props again. They now subscribe to the fields they draw. On a 300-node graph a log line went from tens of milliseconds of main-thread work to well under one.

- **The Execution Log keeps the newest 10,000 lines of a run.** A long training run used to keep every line in memory and copy the whole log on every new line. Older lines are now dropped behind one line that says how many were dropped. Ordinary lines are dropped first, then the Training tab's epoch data, and error lines and lines with an explanation last. The line that just arrived is always kept. A run with more than about 10,000 epoch entries loses its oldest epochs from the Training tab.

- **A new log line no longer re-renders every line already in the Execution Log.** With 5,000 lines, the last update went from about 2 s to well under 0.2 s in our test.

- **The backend starts about a second faster.** Node discovery no longer imports torchvision, whose ops pull in `torch._dynamo` and sympy. The batched MNIST/CIFAR datasets, the Dataset node's default transform and the ImageFolder class list helper are now built the first time a graph uses them. They keep the same import paths and still pickle into DataLoader worker processes. The node catalogue served by `/api/nodes` is unchanged.

- **The examples gallery loads faster.** `GET /api/examples/list` and `/api/examples/tags` keep the last parse of each examples tree and re-read it only when a `graph.json` under it is added, removed, edited or replaced. Installing or switching a pack or project gives a new tree, which is read fresh. The scan also no longer runs on the server's event loop. Median response time is about half of what it was.

- **The editor sends compressed responses to remote browsers.** When the editor is opened from another machine (a non-loopback bind) by a browser that accepts gzip, whole JSON, HTML, CSS, JavaScript, SVG and plain-text responses between 1 KiB and 8 MiB are sent gzip-compressed, which makes the node list about a quarter of its size. A file of those types, such as the editor's JavaScript and CSS, is compressed only for a plain GET; a request for part of a file gets the file as stored. The `q` values in `Accept-Encoding` are honoured, so `gzip;q=0` gets no gzip. Streams (run events, NDJSON, the LLM proxy), other file types such as models and images, and loopback traffic are sent exactly as before.

- **Seeded runs spend far less time per node.** Before each node runs, the engine reseeds the random generators from the run seed and the node's id. torch's own `manual_seed` also queues seed callbacks for CUDA, XPU and MTIA, and records a stack trace each time, even on machines without those devices, where the callbacks can never run. The engine now skips that queueing when none of those devices exists. On a 241-node graph of small tensor ops this cut engine CPU time per run by about 60%. Every generator ends up in exactly the same state, so seeded results are unchanged. If a torch release moves one of the names this relies on, the engine seeds the way it did before.

### Fixed

- **Stop now works on a run stuck downloading a dataset.** A `Dataset`, `HuggingFaceDataset`, `KaggleDataset` or `TextCorpusDataset` node blocked in a download or prepare call (for example offline, retrying a connection) used to ignore Stop. The run stayed running, and seeded runs queued behind it never started. The run is now cancelled within a fraction of a second, and the queue moves on. The abandoned download finishes in the background, on one of four threads set aside for such calls, and its result is discarded. While all four are still held, the next of these nodes fails at once with a message that says why. A seeded run that uses its random numbers while an abandoned call is still running gets a warning in its Runs log that its results may not repeat exactly. Custom nodes can opt in with `ABANDON_ON_CANCEL = True`.

- **`/api/examples/load` answers bad paths with 4xx instead of 500.** A path longer than the volume allows and a folder named `graph.json` give 404; a `graph.json` that is not JSON, or is JSON but not an object, gives 422.

- **A model list with odd ids no longer fails.** An entry in an LLM endpoint's model list whose id is not a non-empty string is now skipped. Such an id used to make the request fail with 500, or reached the editor as a number.

### Security

- **The session token is now served to same-origin pages only.** `GET /api/auth/bootstrap` used to hand the token to any page on the default dev origins (`localhost:3000`, `5173`, `5174`), which could then make authenticated changes, plugin installs included. It now refuses any request whose `Sec-Fetch-Site` is not same-origin, or, from a browser without fetch metadata, whose `Origin` does not match the server's scheme, host and port; a malformed `Origin` is refused too. The CLI and scripts are unaffected. The response is also marked `no-store`.

- **CodefyUI can no longer be framed by other sites.** Every response, a 500 from an unhandled error included, now carries `X-Frame-Options: SAMEORIGIN` and `Content-Security-Policy: frame-ancestors 'self'`, which blocks clickjacking against the editor. It also carries `X-Content-Type-Options: nosniff` and `Referrer-Policy: same-origin`.

- **A newly minted API key is no longer cacheable.** The `POST /api/keys` response, the only place the key's plaintext appears, is now `Cache-Control: no-store`.

- **A PythonScript node can no longer reach the server's real builtins through an aliased `getattr` or a `match` class pattern.** `g = getattr` followed by a computed attribute name, and `case object(__globals__=g):`, both read closed attributes without the editor's gate seeing them, and through a numpy function's globals reached the real `exec`. Class-pattern attribute names are now checked like any attribute, and the script's `getattr`, `setattr`, `delattr` and `hasattr` check the name when they run.

- **In-canvas scripts can no longer read server state through format strings, or slip a closed attribute name past the guards.** A replacement field such as `'{0.__globals__[os].environ}'` built at run time read any environment variable of the server through a numpy function. `.format` and `.format_map` are now allowed only directly on a string literal without `.` or `[` in its fields; use an f-string instead. A `str` subclass that lied in its `__eq__` got past the run-time attribute check, and now only exact strings are accepted as attribute and module names.

- **Opening a project folder that brings its own `.git` no longer runs commands from its git config.** `core.fsmonitor`, diff `textconv` drivers and filter drivers named in `.git/config` ran on the Source Control tab's status poll and diffs. The tab now turns the monitor off, passes `--no-textconv`, and empties every filter driver the config names for reads, whatever its name. The stock git-lfs filter is kept unless the config also names an LFS extension. Reads stay out of submodule working trees, so edits made inside a submodule no longer show in the tab (a submodule whose recorded commit changed still does), and a read never fetches a missing object for a partial clone: the diff reports the file as not found instead. When git cannot list the filter configuration, the status or diff fails with an error and nothing runs.

- **A project's `.env` can no longer set `OPENSSL_*` or `GCONV_PATH`.** `OPENSSL_CONF` can make every child process that uses TLS load a shared library from the project; these names are now refused like `LD_PRELOAD`, even for the project named with `--project`. `SSLKEYLOGFILE` is refused for projects opened at run time.

- **An owned project now asks before loading mods that arrived without a new commit.** A pull whose merge stopped on a conflict left HEAD unmoved with the incoming `mods/` files already on disk, which the "HEAD has not moved" shortcut trusted. So did a squash merge, a `--no-commit` merge or cherry-pick, `git am` and a paused interactive rebase. The shortcut now also requires that no such operation is unfinished and that nothing under `mods/` is staged against HEAD, so the owner's own staged changes under `mods/` bring up the trust prompt too; unstaged edits still do not. A git that times out, or is missing beside a `.git` folder, no longer counts as a project outside git.

- **Run provenance no longer runs commands from a project's own git config.** Recording the commit and dirty state of a run called `git status` outside the hardened git runner. A project folder shared together with its `.git` could therefore run a `core.fsmonitor` command or a filter driver on every graph run. That call now goes through the same runner as the Source Control tab and runs nothing the config names. When the runner refuses the read, the run records its dirty state as unknown.

- **Cloning a plugin at a commit, or at a reviewed commit, no longer runs the git-lfs filter.** Those two checkouts skipped the clone's hardening, so an installed git-lfs fetched from wherever the repository's `.lfsconfig` pointed before the user had consented to anything.

- **A plugin zip can no longer write outside its folder on Windows.** A member such as `pkg/D:evil.py` named a drive in a later path segment, which Windows paths resolve outside the destination. Every segment of a member name must now be one that every OS stores as spelled, and the rule is the same on every OS: a colon, a control character, `<>"|?*`, a Windows device name such as `NUL` or `com1.py`, and a name ending in a dot or space are refused. A plugin that holds a file such as `aux.py` therefore no longer installs anywhere. Each member is also checked to land inside the install folder before it is written.

- **Secrets no longer reach the server log.** Logging now redacts secrets on every log handler, uvicorn's own handlers included. Before this, the editor's session token was written to the server's output on every WebSocket connect (uvicorn logs the `?token=` query at INFO), and a key in a custom LLM endpoint's URL (`https://user:key@host`, `?key=`) went to stderr and `codefyui.log` through httpx's request line. The whole value of a Cookie, Set-Cookie, Authorization or Proxy-Authorization header (the scheme word, such as Bearer, is kept), API-key headers, URL credentials, token-named query parameters (also when the name is percent-encoded, as in `%6bey=`), token, password and secret fields in logged JSON, and provider key shapes are replaced by `[REDACTED]`. The patterns scan a long logged blob once.

- **The ChatGPT sign-in token file is private from its first byte.** It is now created 0600 inside a 0700 directory and replaced atomically. It used to be created with the umask's mode (usually world-readable) and chmod-ed afterwards, and a failed write truncated it.

- **The LLM proxy caps what it reads from an upstream.** An error answer is read only as far as the 500 characters shown (at most 2,000 bytes) and for at most 10 seconds, and a model list up to 8 MB (past that the answer is "too large") and for at most 30 seconds. A gzip or deflate body is inflated only up to the same limit. A custom endpoint can no longer make the server buffer an unbounded body or hold a request open by sending bytes slowly.

- **Recorded worker paths can no longer name a file outside the data folders on Windows.** A mount or transfer artifact path containing a backslash, a drive (`C:`), an alternate data stream or a NUL is now refused on every OS. Before, on a Windows control plane, `models/C:/Windows/win.ini` resolved to `C:Windows\win.ini`.

- **Agent file reads no longer accept Windows short names.** A path part that exists but that its folder lists under another name, such as an 8.3 alias like `GIT~1` for `.git`, is refused. Such a part previously got past the `.git/`, dotenv and credential-name rules.

- **An empty graph name is refused.** Saving a graph named `""` wrote its files into the `graphs/` folder itself (project mode) or into a hidden `graphs/.json` (flat mode). The save now answers 400.

- **The file listings no longer show symlinks that lead out of their folder.** This covers `/api/images`, `/api/files`, `/api/models` and `/api/media`. Download and delete through such links were already refused; the listing no longer reveals the outside file's size. `/api/media` also leaves out a file under a linked folder, such as a Windows junction, and the examples gallery leaves out a `graph.json` linked from outside its examples folder.

- **Inline media is served with `X-Content-Type-Options: nosniff`, and a file still being received is not served.** `/api/media` also answers 404 instead of 500 for a name longer than the volume allows.

- **An image note only draws inline image data.** A graph file could set an image note's content to a remote URL, which the editor fetched as soon as the graph opened. That told a third party who opened the file, when and from where. Only `data:image/` and `blob:` sources are drawn now; anything else shows the empty note.

- **Formulas in descriptions have a size limit.** react-katex ignored KaTeX settings, so `\rule{100000em}{100000em}` in a node or step description could paint over the whole editor. KaTeX now runs with trust off, an expansion limit and a 20em size cap. A formula nested thousands of levels deep, which made KaTeX fail and showed the crash screen, is shown as plain text.

- **Plugin assets cannot run as pages.** An HTML or SVG file in a plugin's `assets/` directory was served as a live page at the editor's origin, even for a plugin that declares no browser code. Assets are now served with `Content-Security-Policy: sandbox` and `nosniff`.

- **Plugin repository links accept only web addresses.** A `javascript:` or `data:` URL in a plugin record is shown as text instead of a link.

- **CI no longer runs tag names as shell code.** Release tags and workflow inputs used to be spliced into scripts in install-check.yml and release-build.yml. A tag such as `1.0.0$(...)` is a valid git ref and matches the release trigger, so it ran on the runner. These values now reach the scripts through environment variables. A tag or input that is not version-shaped now fails its step before it is written to `$GITHUB_OUTPUT`, where a newline could have added a second output, and the release build checks out `refs/tags/<tag>`.

- **The CI workflows now run with least-privilege tokens and pinned actions.** Every action is referenced by commit SHA. No checkout leaves the job token in `.git/config`, and workflows without a `permissions` block now get a read-only token. The Pages write and OIDC permissions belong to the deploy job alone, and the release asset is built without the shared pnpm cache.

- **The installers fetch a pinned, checksummed uv.** `install.sh`, `install.ps1`, `cdui`'s uv bootstrap and CI now use astral's versioned installer for uv 0.13.8, which checks each download against an embedded sha256. Before, they ran whatever `astral.sh/uv/install.sh` served that day.

- **`cdui update` and the installers accept only version-shaped release tags.** On Windows, `cdui update` passed the tag to `git checkout` through cmd.exe, where a tag containing `&` would start a second command, and a tag starting with `-` was read as a git option on every platform. Tags from the GitHub API, the release page or `CODEFYUI_RELEASE_TAG` must now consist of letters, digits and `._+-`.

- **The installers and `cdui update` install the release tag, never a branch of the same name.** They now check out `refs/tags/<tag>`. Before, `git checkout <tag>` and `git clone --branch <tag>` took a branch of that name over the tag, or created one. A `CODEFYUI_RELEASE_TAG` that names only a branch, such as `main`, is now refused.

- **Starlette 1.3.1 and python-multipart 0.0.31 are now the minimum versions.** The update fixes Starlette's Host and path validation behind `request.url`, its form limits and Windows `StaticFiles`, as well as the multipart form parser. An existing install picks it up on its next `cdui update`. The lockfile also moves urllib3, idna, anyio, certifi, aiohttp, Pillow and others to patched releases, and the frontend's Vite and Vitest tooling, and the docs site's build toolchain, move to patched releases.

## [3.5.0] — 2026-11-28

### Added

- **A built-in `author-project-node` skill, and better build and training skills.** The new skill teaches an agent to write a node into the project's `mods/nodes/` (a minimal `BaseNode`, `project:<NODE_NAME>`, and that the node appears only after the user trusts the mods and reloads nodes); its example is loaded by a test. `build-graph` now says to start from the nearest example and copy its data paths, to load data with catalog nodes rather than a `PythonScript`, which modules a script may import, how dynamic ports work, and to lay out only when nodes or wires changed. `train-and-evaluate` says what to do when a run fails: read the error, fix the graph, then ask to run again.

- **Plugin API v7: save and open graphs.** `workspace.saveGraph({tabId?, name?, overwrite?})` saves a tab exactly as the toolbar's Save does, without dialogs: in place when the tab is bound and no other name is given, as a new graph otherwise, refusing another graph's name unless `overwrite` is true. `workspace.openSavedGraph(name, {activate?})` opens a saved graph as a click on its Graphs panel row does, into a tab bound to it or by raising the tab that already holds it. Both return a code instead of throwing. Every `workspace.tabs()` and `snapshot()` row gains `unsaved` and `savedGraph` (`{name, file}` or null). `apiVersion` is 7; everything is additive, and the v6 contract is kept as a compile-time check.

- **Project files and data files for agents.** `GET /api/agent/files` lists a project folder or reads a text file (64 KB, with the whole file's sha256), and `PUT /api/agent/files` writes one text file with compare-and-swap on that hash. Reads refuse `.git/`, dotenv files, other hidden paths and secret-shaped names (`*.pem`, `id_rsa*`, `credentials*` ...). Writes are limited to `mods/nodes/*.py`, `mods/presets/*.json`, text files under `docs/`, `notes/`, `data/` and `assets/data/` with listed extensions (not `data/samples/`), and `.md` at the project root. Links are never followed. A file written into `mods/` always goes through the mods trust prompt before it loads, even in a project you own whose HEAD has not moved. `GET /api/agent/data-files` lists the bundled samples, the project's data files and the uploads as a node parameter spells them, with CSV columns. All three need the session token, GETs included; `api.http.fetch` sends it for same-origin `/api/agent/` requests. `GET /api/agent/context` adds `git`, `graph_format` and `mods` to `project`. When an agent's write into `mods/` comes back with `mods_consent_required: true`, the editor reads the mods status at once: the project chip shows a mods icon and a toast names the file with a **Review and load** button, which reloads nodes and opens the trust prompt. Nothing loads before you agree. `GET /api/agent/files` reads `data/samples/...` from the bundled samples when the project has no such file (`bundled: true`, read-only), and lists them in the root, `data` and `data/samples` listings, so an agent can read the same `data/samples/iris.csv` that `CSVReader` reads. The `author-project-node` skill no longer has the model ask for **Trust these files completely** by default: it says which scan finding to expect from the code it wrote (a table checked against the scan), and the box is needed only when the prompt lists a finding for that file.

### Changed

- **The LLM proxy relays reasoning and says why a request failed.** Reasoning the upstream streams (OpenAI-compatible `delta.reasoning`/`reasoning_content`, Codex reasoning events, Anthropic thinking deltas) is sent as `{"type": "reasoning_delta", "text": ...}` and never added to the answer; `/api/llm/models` advertises it as `capabilities.reasoning_stream`. A failed request names the exception class and what happened ("ReadTimeout: the endpoint sent no data for 600 seconds", "ConnectError: cannot reach 127.0.0.1:11434") instead of an empty message, and the server log gets one line with the class, provider and model. The read timeout is 600 seconds for Custom endpoints and 120 for the others; `CODEFYUI_LLM_READ_TIMEOUT` sets it for all. A transport error before any byte of the response arrived is retried once; a timeout or an error after data arrived is not.

### Fixed

- **Three layout fixes left from the density pass.** The stale-window banner sits below the toolbar instead of over its middle. With the Large text size, the toolbar moves Reload Nodes and Custom Nodes into the File menu at the window widths scaled by 1.15, so the 13-inch (1470px) English toolbar stays on one row. The Template Gallery is up to 1600px wide (was 1400) and 86% of the window high (was 82%), so a 1920x970 window shows 22 whole cards instead of 16.

- **The bundled image and MNIST are found in a project.** In project mode `ImageReader` looked for `test_digit.png` only in the project's image folder, so Diffusion/Forward-Process failed, and `Dataset` always used `<project>/assets/data`, so the first quick-start example downloaded MNIST on a fresh install. Both now follow the bundled-samples rule: the project's copy wins, else the copy the install ships, read in place (`download=False`, nothing is written into the install), else the old behaviour. Only files listed in `backend/data/bundled-files.txt` count as bundled, so an upload in `backend/data/images` never turns up in a project. `GET /api/agent/data-files` lists the bundled image (`kind: "image"`) and MNIST (`kind: "dataset"`).

- **Validate reports a PythonScript import the run would refuse.** `/api/graph/validate` used to answer valid for a script importing `sklearn.datasets`, and the Tier-0 policy refused it only when the graph ran. Validate now runs the same gate and reports a `script_policy` error naming the node, the line and the modules a script may import. The script's `code` parameter lists those modules, and the path parameters of `CSVReader`, `DocumentLoader` and `TextCorpusDataset` say how to name a bundled sample.

- **Plugins can wire the ports a node's params create.** `applyOperations` checked a `connect` against a node's default ports, so after `add_node PythonScript {output_ports: 2}` a wire from `out2` was refused. It now checks the ports the node instance has, the ones the canvas draws (PythonScript, Split, ComposeTransform, Switch), including ports created earlier in the same batch. A `set_params` that removes ports removes their wires as the canvas does and lists them in `removed_edge_ids`, and a wire on a Switch's last input adds another input as on the canvas. `getNodeDefinitions()` gives such nodes a `dynamic_ports` field naming the param that sets each side's ports.

- **The bundled digits examples run in a project again.** In 3.4.0's default project mode `CSVReader` resolved `data/samples/digits.csv` inside the project, so the seven examples that read it failed with "file not found"; only `data/samples/iris.csv` had been exempted. Every reader node (`CSVReader`, `DocumentLoader`, `TextCorpusDataset`) now shares one rule: a relative `data/samples/...` path without `..` names a bundled sample, read from the project when the project has a file at that path and from the install otherwise, whatever the working directory. A missing file's error names every place that was looked in and, when the path looks like a sample, lists the samples that exist.

## [3.4.0] — 2026-11-28

### Added

- **Graphs stored as folders (storage v2).** In a project whose manifest has `[storage] graph_format = "dir"` (new projects from the server and `cdui project init`), a new graph is saved as `graphs/<name>/`: `index.json`, one file per node, long text parameters such as code as their own `.py`/`.txt` files, `edges.jsonl`, and a folder per block. Editing one parameter rewrites one file and a save that changed nothing writes nothing. A save is checked in memory before any file is written and refused (500) if the files would not read back as the graph. Repairs needed to read a folder are shown once in the editor and never saved without you; `cdui project validate` lists them and fails. Existing graphs keep their form. See `docs/docs/usage/project-directories.md#graphs-stored-as-folders`.
- **`cdui project migrate`** converts a project's graphs between single files and folders, verifying each one before removing its old form.
- **Graphs merge by key.** A new project's `.gitattributes` marks a folder graph's `edges.jsonl`, `index.json` and the layout files `merge=codefyui`; Source Control's merges use a three-way merge by wire, node id and index key, so two branches that each add nodes and wires merge cleanly. `cdui project git-setup` sets the same up for merges run in a terminal. Anything the merge does not understand, and every real conflict, falls back to git's line merge.
- **`GET /api/git/graph`** returns a saved graph's logic at the working tree, the index, `HEAD` or a commit, for single files and folders alike. Source Control shows a folder graph as one row with a summary of what changed, and stages, unstages or discards the whole folder with its layout file.
- **A default project.** A fresh install (no project named, no `CODEFYUI_GRAPHS_DIR`, no graphs in `backend/data/graphs`) opens `~/CodefyUI-Projects/workspace`, created the first time with its own git repository on `main` (or your `init.defaultBranch`) and one commit, `Initial project`, holding the starter files. `CODEFYUI_PROJECTS_ROOT` moves the folder; `CODEFYUI_DEFAULT_PROJECT=0` turns it off. The last open project is reopened at the next start (`<user data>/projects.json`). See `docs/docs/usage/project-directories.md#the-default-project-and-switching-projects`.
- **Switching projects in the editor.** The toolbar's project chip shows the open project, its git branch and a dot for uncommitted changes (below 1600px wide, the name alone, with the branch in its tooltip and the first row of its menu, and **Reload Nodes** moves from the toolbar into the **File** menu, so the toolbar stays one line), and opens a recent project, a folder, a new project or an https clone. A new project, like the default one, starts on `main` with an `Initial project` commit; a project name is checked as you type. Refusals the server words with only a path (`not_a_project` and the like) are shown in the page's language. Switching reloads the page; each project keeps its own tabs. A switch is refused, with the reason, while runs are running or queued, a study runs, an install runs, a git operation runs or a connected worker declares this server's mount label with its own folder. A window left on the old project notices when you return to it and offers to reload, and a write from it is refused (409 `project_changed`, from the new `X-CodefyUI-Project` header; requests without the header, such as the CLI's, are unaffected).
- **`/api/projects`**: `GET`, `POST open`, `create`, `clone`, `trust`, `import` (`GET` and `POST`), `DELETE recent` and `GET browse` (loopback only). See `docs/docs/advanced/api-reference.md#projects`.
- **Putting the graphs from before projects into a project.** In flat mode the project chip offers to copy the graphs in `backend/data/graphs`, and the models, images and media files they reference (each listed with its size), into a new project. Everything is copied; nothing in `backend/data` is moved or changed.
- **Runs panel: This project / All projects.** `GET /api/runs?scope=project|all`, rows carry `data_root` and `project_dir`.
- **Examples carry a main tag and tags.** A `graph.json` `gallery` block is now `{"main_tag", "tags", "order", "family"}`: `main_tag` is one of `quickstart`, `training`, `llm`, `data`, `evaluation`, `research`, `deploy`, `architectures`, `concepts`, `papers` and `courses` (the server files an example with none under `plugin` or `other`), and `tags` are up to six lowercase, hyphen-joined words, an invalid one dropped on its own. `family` is used only under `architectures`. See `docs/docs/usage/examples-gallery.md#adding-an-example`.
- **`GET /api/examples/tags`** returns the non-empty main tags in gallery order and every free tag, each with its count.
- **Main-tag chips, tag filters and tag search in the gallery.** The empty-canvas overlay and the welcome screen show a chip per main tag with its count, open on Quick start, remember the last chip per browser, and start with a **Blank graph** card. The Template Gallery has the same chips (opening on All), a **Filter by tag** row of the tags used by three or more examples (the rest under **More tags**, several selected meaning all of them), clickable tags in the details pane, and an empty state with **Clear filters**. Search in the Template Gallery and the sidebar's Templates tab matches tags and their translated names.
- **Fifteen practical built-in examples**, each offline, seeded and done in a few seconds on a CPU. Data: **Inspect a dataset first** (`Data/Dataset-Inspection`), **Split and check for leaks** (`Data/Split-And-Leak-Check`). Training: **Early stopping, keep the best** (`Training/Early-Stopping-Best-Checkpoint`), **Transfer with a frozen backbone** (`Training/Transfer-Frozen-Backbone`; pretrain on ten digits, learn a new label from 20 images). Evaluation: **Five seeds, mean and spread** (`Evaluation/Multi-Seed-Mean-Std`), **Evaluate a saved checkpoint** (`Evaluation/Checkpoint-Confusion-Matrix`), **Compare two checkpoints** (`Evaluation/Compare-Two-Checkpoints`), **Project embeddings to 2D** (`Evaluation/Embedding-Projection-2D`). Experiments: **Find a learning rate** (`Research/LR-Range-Test`), **Learning rate x batch size** (`Research/LR-BatchSize-Grid`), **Ablation: input scaling** (`Research/Ablation-Input-Standardization`). Deploy: **Train and export a classifier** and **Serve a classifier over HTTP** (`Deploy/Classifier-Service/`; the second loads the weights the first writes). LLM: **Measure retrieval hit rate** (`LLM/RAG-Retrieval-Hit-Rate`, no pack needed) and **Fine-tune a tiny char LM** (`LLM/Finetune-Char-LM-Custom-Text`). The gallery now holds 87 built-in examples.
- **`FreezeParameters` node** sets `requires_grad` for a model's parameters by name prefix, for training only a new head on a frozen backbone.
- **Bundled sample `backend/data/samples/digits.csv`**: the 1,797 8x8 UCI handwritten digits (CC BY 4.0, credited in `THIRD_PARTY_NOTICES.md`), used by seven of the new examples.
- **Project mods.** A project can carry its own nodes in `mods/nodes/*.py` and preset cards in `mods/presets/`. They are named `project:<NODE_NAME>` (a bare name never resolves to one, so a project `Conv2d` leaves the built-in alone) and the palette says where each node comes from. Nothing in `mods/` runs until you agree: a project you open or clone lists every file with its size, line count, scan result and node names, and the plain warning that these files are Python run with your permissions and the scan is a hint, not a sandbox. Consent is for exactly those bytes; a change asks again at the next load. **Not now** opens the project without them; a graph that uses them shows **NOT LOADED** nodes and a banner, saves them unchanged, and run, validate and publish say why they fail. Symbolic links, compiled files, `__pycache__` and packages under `mods/nodes/` are never loaded, and when any is there nothing in `mods/` loads. A project this install created loads its own edits without asking while its git `HEAD` stays where its baseline (recorded at creation and at every load, mods or not) saw it; mods that arrive through a pull ask, including the first ones. When `mods/` changes on disk after loading, the editor says so and checks only when asked. Files that are never loaded are marked so in the prompt. See `docs/docs/usage/project-directories.md#project-mods`.
- **`cdui project mods <dir>`** shows the scan and sha256 of `mods/`; `--trust` asks and records consent (`--yes` for CI, which is consent to run the code; `--full` also runs files with findings); `--write` rewrites the manifest's informational `[mods]` block, which `cdui project validate` checks against `mods/`.
- **`cdui project freeze --used-only`** pins only the plugins the project's graphs use.
- **`GET /api/projects/mods`** and **`POST /api/projects/trust-mods`**; `GET /api/projects` and every switch answer with a `mods` status.
### Changed

- **More of the screen for the graph (density pass).** The root font size no longer grows with the window (16px up to 1470px wide, 16.4px at 1920px; it was 17.7px on a 1080p window), and Small, Default and Large multiply it as before. The toolbar is one 44px row down to a 1280px window, with **Custom Nodes** in the **File** menu below 1400px. A node palette row is the node's name and one line of its description (39px, from 66px); a **Names only** button shows 28px rows, the category headers are shorter, and *Drag nodes onto the canvas* shows until the first drop. The results panel starts collapsed to its tabs, opens at 160px on the first output, and remembers the height and state you choose. The blank tab's title block is smaller, its cards are 12rem with six per row on a wide window, its main-tag chips are one row that scrolls sideways (with the mouse wheel too, the chosen chip kept in view, and a fade on each side that has more), and cards cut off at the bottom fade out. Node cards are about 15% shorter at the same width, with the port press targets 8px apart. The config panel, the Inspector and the Template Gallery take less padding, and canvas tabs can be 72px wide. On a 13-inch (1470x840) window with no output yet, the canvas is 31% larger and the palette shows 14 nodes instead of 5.
- **`cdui project restore` asks before installing a pin the lockfile does not have**, after showing its source, the modules it asks to import and its capabilities; in a script pass `--yes`. A restore without a terminal and without `--yes` installs nothing for such a pin.
- **`cdui project freeze` edits the manifest in place**, so comments and tables it does not own stay as you wrote them, and it also writes `[mods]`.
- **A folder graph's `requires.mods` lists its `project:` nodes**; custom nodes installed on the author's computer are listed under `requires.custom`. An `index.json` written before this still reads.
- **A run that uses `project:` nodes is refused for any target but This server** (a named worker or `any`), before it starts.
- **The plugin id `project` is reserved** for project mods: a plugin manifest declaring it is refused.
- **A project's `.env` needs consent when the project was not created by this install.** Opening any other folder, or a clone, lists the variable names (never the values) and loads them only after you agree; the answer is remembered per file contents in `<user data>/trust.json`. Names that change how programs start, where packages come from, how git and shells run, or where traffic goes and which certificates it trusts (`PATH`, `PYTHON*`, `LD_*`, `PIP_*`, `UV_*`, `GIT_*`, `XDG_*`, `BASH_ENV`, `*_PROXY`, `SSL_CERT_*`, `REQUESTS_CA_BUNDLE`, `CODEFYUI_*` and others) are never loaded at run time, in any letter case; names ending in `_URL`, `_BASE`, `_ENDPOINT`, `_HOST` or `_API_BASE` are marked in the prompt, because they can send requests and their keys to another server. A project named with `--project` / `CODEFYUI_PROJECT_DIR` loads its `.env` as before.
- **A project's `.env` can no longer set `PYTHON*`, `LD_*` or `DYLD_*`, not even for the project named with `--project` or `CODEFYUI_PROJECT_DIR`.** These choose which code the interpreter and the dynamic loader run in the server's child processes (runs, workers, installs), and a cloned repository can commit them as easily as an API key. They are skipped, listed as blocked in `GET /api/projects`, and named (never their values) in the server log; every other variable in that `.env` loads as before. If you relied on one, export it in your own shell before `cdui start`.
- **Runs and app versions record their project.** A run's files (artifact list and download, deleting the run) answer 409 `run_project_not_open` while another project is open, and retention leaves that project's runs alone until it is open again; an app version published from another project answers 409 `app_project_not_open`, and resuming a study (or plugin job) that ran in another project answers 409 `study_project_not_open`. Project paths are compared in the spelling the disk lists and by identity, so on macOS and Windows another letter case is the same project and does not get past the locations a project may not be in. Runs and versions from before this release behave as before. Database migration 19 adds `exec_runs.data_root`, `exec_runs.project_dir` and `app_versions.project_dir`.
- **Existing projects and flat installs are unchanged**: a server started with `--project`, `CODEFYUI_GRAPHS_DIR` or graphs in `backend/data/graphs` opens exactly what it opened before, and no file format changes.
- **The gallery is ordered practical first**: Quick start, Training, LLM & RAG, Data, Evaluation, Experiments, Deploy, then Architectures, Concepts, Papers and Courses. Examples that were under Concepts moved to Data or Evaluation where that is what they show, **Classify Iris with sklearn KNN** joined Quick start, and **Pretrain an LM on TinyStories** moved from Training to LLM & RAG.
- **`GET /api/examples/list` is sorted by main tag, `order` and name** instead of by path, and each entry adds `main_tag` and `tags`. `section` is deprecated: it is still served, equal to `main_tag`, and a file that sets only `section` is still read through it, so third-party plugin examples keep working unchanged.
- **The examples of the built-in plugin packs are listed under Courses**, one sub-heading per pack. A plugin example that declares a main tag is listed under it; one that declares none is under Plugin packs.
- **Example cards show up to two tags** (and `+n`) instead of the example's folder.

### Fixed

- **The mods prompt names a capability in the page's language** (`需要網路`, not `需要 network：可連線任何主機…`), with what granting it costs in the tooltip, and a one-line file reads "1 line".
- Reconnecting one end of a wire no longer moves the wire to the end of the graph's edge list, which changed the saved order of every wire after it.
- A note added while inside a block is no longer lost when you leave the block (or save while inside it).
- A graph that cannot be read, or that exists both as a folder and as a single file, no longer empties the Graphs panel: it is listed, greyed out, with the reason. Opening it answers 422 instead of 500.
- A graph name longer than 100 characters is refused with 400 instead of failing with 500; Windows reserved names (`CON`, `aux`...) are saved with a trailing `_`.
- Renaming a graph to the same name in another letter case works on macOS and Windows.
- On Windows, graph files, layout files and the projects registry are written with LF line endings, as the docs and the project `.gitattributes` say; they were written CRLF.

## [3.3.0] — 2026-11-27

### Added

- **Agent Skills: a plugin can give its agent standard `SKILL.md` skills through `/api/skills`.** Skills follow the open Agent Skills specification and are found in the open project's `skills/`, the user data folder's `skills/` (where `POST /api/skills/install` puts a folder, a `.zip`/`.tar.gz` or an HTTPS git repository), enabled plugins, the install's own `skills/`, and any folder named in `CODEFYUI_SKILLS_EXTRA_DIRS` (empty by default). The first valid, enabled skill of a name is used and the others are listed as shadowed; a broken skill is listed with its issues instead of breaking the list. Nothing in a skill is run, files outside a skill cannot be read, and installs are capped at 20 MB and 500 files and folders per skill (100 MB and 5,000 per source) with zip-slip, absolute members and symbolic links refused. A source may hold several skills (`skills/`, `.claude/skills/`, `.agents/skills/`), all installed at once, and a git URL may name one folder with `#sub/path`. Install and delete are refused on a server not bound to loopback unless `CODEFYUI_ALLOW_REMOTE_SKILL_INSTALL=1`; a skill or `AGENTS.md` that is a symbolic link out of a project or plugin is never read; frontmatter is capped at 16 KB and may not use YAML aliases. Three built-in skills, `build-graph`, `train-and-evaluate` and `run-experiments`, carry the graph-building, training and experiment knowledge that Graph Copilot kept in its prompt, checked by a test against the real node catalog. `pyyaml` is now a direct dependency. See `docs/docs/advanced/skills.md`.
- **Plugins can open a side panel beside the canvas (plugin API v6, `dock: 'side'`).** A side panel is its own column at the far right, from under the tab bar to the bottom of the window across the Results panel, sized for an agent's conversation: resizable from its left edge by mouse or keyboard, with its width and open state remembered per panel, a toolbar toggle per panel that can carry a status dot (`badge`: attention, working, done), and `Ctrl/Cmd+Shift+X` for the one used last. One shows at a time, with tabs when several plugins add one. `api.ui.setPanelOpen` / `isPanelOpen` open and read it from code. While one is open on a window narrower than 1680 px the Inspector starts collapsed; with a node selected below 1440 px the node panel collapses to its rail; and below 1100 px the panel floats over the canvas with a close button. The toolbar's app buttons sit 4 px apart so a 13-inch toolbar stays on one line with a toggle added. `apiVersion` is now 6; plugins written for 5 work unchanged (`contract.v5.assert.ts` freezes the v5 contract).
- **`GET /api/agent/context` tells an agent plugin where it is.** It returns the open project (folder, name and graphs), the project's `AGENTS.md` instructions (up to 32 KB) and the summaries of the skills in use, or `null` for each part that does not apply outside project mode.
- **Twelve built-in examples, one per group of nodes no example used before.** Training: **Augment, then train** (`ComposeTransform`, `RandomRotation`, `ColorJitter`, `RandAugment` and `ResizeTransform` wired into a Dataset's `train_transform`) and **Resume from a checkpoint** (`CheckpointSaver` → `CheckpointLoader` → `start_epoch`). Paper reproductions: **GroupNorm holds at batch 2** (Wu & He 2018; BatchNorm 0.70 vs GroupNorm 0.95 at batch size 2, with a batch-32 control at 0.96). LLM: **Data mix ratios** (`DataMixDataset` over two bundled text files, offline). Concepts: **K-fold cross-validation** (`KFoldSplit` + `LinearRegression`), **Reduce and Switch**, **Tensor ops tour** (`Split`, `Stack`, `RowSelector`, `AvgPool2d`, `TensorStats`), **Image batch IO** (`ImageWriter` → `ImageBatchReader` through a `ResizeTransform` chain), **Conv1d classifies sequences** (a temporal CNN beside the RNN examples), **Reward model from preferences** (`BradleyTerryLoss`, RLHF step 1), **Discounted returns** (`Discount` at three gammas) and **One backward pass** (`Embedding` gradients through `BackwardOnce` and `TensorStats`). Every one runs offline on a CPU in seconds, is seeded, and its test pins the numbers its overview note quotes. The gallery now holds 72 built-in examples; the new ones sit under `examples/Others/` and the existing topic folders.
- **`ImageBatchReader` has an optional `directory` input and `ImageFolderDataset` an optional `path` input.** A wired value replaces the setting, follows the same data-directory rules, and orders the read after the node that produced the folder, which a trigger edge never did.
- **`cdui install --gpu` and the Package Center offer the PyTorch builds `cu129`, `cu130`, `rocm6.3`, `rocm6.4`, `rocm7.0` and `xpu`** (Intel GPUs, Linux and Windows). Auto-detection recommends `cu130` for NVIDIA driver 580 or newer, `cu129` for 575 or newer, and `xpu` when `xpu-smi` is on PATH; the build picker names the hardware of each build (`cu130 (CUDA 13.0)`, `xpu (Intel GPU)`). Runs do not use Intel GPUs yet: the runtime's device list is unchanged.
- **A plugin installs from a folder or an archive on the server's disk.** `cdui plugin install` and the Plugin Center take `/abs/path`, `./rel`, `~/x` or `file:///x`, pointing at a folder, a `.zip`, a `.tar.gz` or a `.tgz`, for a plugin handed out on a USB stick or a shared drive. It goes through the same manifest check, AST gate, consent, dependency install and staging as a GitHub install, is pinned to the sha256 that was reviewed (a folder edited between review and install is refused), and is recorded as `source_kind: "local_copy"`; Update is not offered. New refusal codes `local_not_found` and `source_refused`. See `docs/docs/usage/plugin-center.md#installing-from-a-folder-or-an-archive`.
- **A plugin installs from any HTTPS git host** (GitLab, Gitea/Forgejo, Codeberg, Bitbucket, a self-hosted server) as `https://host/owner/repo[@ref]`. The server clones with `git` (https only, no credential prompts, submodules off, a 5-minute deadline and a size cap), installs the commit that was reviewed, records `source_kind: "git_url"`, and offers Update; github.com URLs keep using the GitHub API. New refusal codes `git_unavailable`, `git_not_found`, `git_timeout` and `git_failed`. See `docs/docs/usage/plugin-center.md#installing-from-another-git-host`.
- **Offline pack install for machines without internet.** `cdui packs export <pack> [--items a,b] <dir>` bundles an installed pack's model files and the wheels its Python packages need for this platform; `cdui packs install <pack> --from <dir>` installs the bundle on another machine after checking it against the catalog (ids, revisions, digests), so a bundle can never add a pack or item the catalog does not know. `POST /api/packs/{id}/install` accepts `from_dir` behind the same loopback gate. See `docs/docs/usage/optional-packs.md#offline-install`.

### Changed

- **The Plugin Center's "Install from GitHub" box is "Install from a source"**, with a line listing the shapes it takes; a row shows "Local copy" with its path, or links the git-host URL it came from. Every plugin archive is capped at 20,000 members, and zip archives are accepted.
- **`ImageWriter` takes a TENSOR on its `image` input**, so `TensorCreate` or `DatasetBatch` output connects. A batch of more than one image writes one file per image with a zero-padded index, and new `paths` and `directory` outputs name what was written. A batch used to save only its first image.

### Fixed

- **Built-in and pack examples no longer open with overlapping cards or notes.** Every example was measured on the canvas; 40 overlaps in 23 graphs are moved apart.
- **Six example graphs saved params their nodes stopped defining** (`dropout` on GRU, LSTM and MultiHeadAttention; `alpha` on Multiply; `bias` on Linear). The deep pack's Conv2D Kernel Effects set its activation through a stale `type` key and only ran ReLU because that is the default; it now sets `function`.
- **`TextCorpusDataset` finds bundled `data/samples/` files from any working directory and in project mode**, the rule `DocumentLoader` already applied.

### Internal

- **Backend tests set `app.state` through a new `app_state` fixture, so they pass with pytest 9.2.** pytest 9.2's `monkeypatch.setattr` (pytest#10644) takes the value to restore from the target's `__dict__`, which starlette's `State` does not use, so every patched `app.state` attribute was deleted at teardown, even one the app had set, and one patched twice in a test failed with `KeyError`. The fixture patches `app.state._state` with `monkeypatch.setitem`, which restores the real previous value under any pytest version.
- **`test_ssh_launch.py` no longer reads a fake ssh's log line while it is half written.** A poll on Linux could see an append in progress and fail with `JSONDecodeError`; the reader now parses only complete lines, and the fake writes each line in one `write`.

## [3.2.0] — 2026-10-22

3.2.0 completes the control-plane / worker split that 3.1.0 started (#764).
A worker's GPU can be shared by memory budget, one-shot workers come up
inside SLURM jobs and ssh commands, and worker runs can keep their files in
an S3 or MinIO bucket, record their outputs for the Teaching Inspector, and
outlive a control-plane restart. Studies enforce their budgets on the
server, show in a Studies panel, and plugins can submit them as durable
jobs. `TrainingLoop` can train one model across the GPUs of a worker run
(`strategy: ddp`). A run can record which dataset files and model weights it
read, and a worker run records the environment that executed it. The `eval`
pack scores free text with BLEU and ROUGE-L and evaluates visual question
answering. Everything new is off by default: a run with no target executes
exactly as in 3.1.1, the exported Python script is unchanged, and the
`single-node-parity` check holds both to that. New guides:
`docs/docs/usage/studies.md`, `docs/docs/usage/eval-pipelines.md` and
`docs/docs/advanced/execution-design.md`.

### Added

- **A run can record which dataset files and model weights it read, and a worker run records the environment of the process that executed it** ([#344]). The new run option `provenance` (`"identity"` or `"content"`; **Data and model provenance** in the Queue on... dialog) gives `CSVReader`, `Dataset`, `ImageFolderDataset`, `HuggingFaceDataset`, `KaggleDataset`, `ModelLoader`, `CheckpointLoader` and `HFTextGenerate` one record each: the source, the resolved revision where one exists (a Hugging Face commit, a Kaggle version), the row count where the node knows it, and a content identity labelled as a stat identity (path, size and modification time) or a sha256 content hash. Content hashing is incremental, so unchanged files are not read again on later runs, and it does not block other runs from starting; the walk follows directory symlinks, a pack's digest leaves out virtual environments, build output and file-manager metadata, and a pack inside a git checkout is listed by `git ls-files`. A missing or unreadable input leaves the digest `null`, unknown facts are explicit nulls, and paths are never recorded relative to a filesystem root or the home directory. `GET /api/runs/{id}` returns the records as `provenance` and the Runs panel shows them under **Data and models**; without the option nothing changes. The environment fingerprint moves to `schema_version` 2: a linked local pack is identified by the digest of its files (`revision_kind: "content-sha256"`), and every pack gets `content_sha256` and `immutable`. A worker's run subprocess now reports its own fingerprint (with the agent's device facts) and torch numerics, which replace the ones from the agent's handshake (`execution_facts.fingerprint_source`), so a worker updated after its agent started records what actually ran. Migration 017 adds `exec_run_provenance`.
- **`TrainingLoop` can train one model across the GPUs of a worker run (`strategy: ddp`)** ([#792]). The new **strategy** param (Advanced; `single` by default, which trains as before) set to `ddp`, in a run queued on a worker with a device set of two or more CUDA cards, makes the run subprocess start one process per card (a rank; the ranks meet through a file in the run's directory and talk NCCL over the loopback interface only, so the worker opens no reachable port) and train with `DistributedDataParallel`: each rank reads its own `DistributedSampler` share of the loop's loaders at the DataLoader's `batch_size` (per card), gradients are averaged every step, `train_loss`, `val_loss` and `val_accuracy` are computed over every rank's batches (the sampler's padding samples left out of validation), rank *k* of a seeded run is seeded with the seed plus *k*, and **Stop** ends every rank at the same batch. Rank 0 executes the graph and owns the pipe to the agent, so the run has one event log, one set of metrics and one interrupt or periodic checkpoint; the other ranks execute only the loop and the nodes that feed it, after rank 0 reaches the loop. A rank that fails or dies fails the run with its error (and the tail of its own output log) and stops the others, and no rank outlives the run. With memory budgets each rank is capped to its own card's budget and to nothing on the set's other cards, and peak memory is the per-card maximum. Everywhere else (the canvas, a run on this server, one card, a loop inside a block, an exported script) a `ddp` loop trains in one process with a `ddp_not_available` warning, and **Export as Python** warns about it; the exported script of a graph without `strategy: ddp` is unchanged, `strategy: single` included. Verified with `gloo` on the CPU and on one CUDA card and with NCCL on one card; training on several cards with NCCL was not run on multi-GPU hardware. See [Multi-GPU Execution](https://docs.codefyui.com/usage/multi-gpu#ddp).
- **A run on a worker can record its outputs, and the Teaching Inspector reads them from the worker** ([#789]). `record_outputs` is no longer refused for a worker target (the Queue on... dialog offers Record node outputs for workers too, with a hint that the outputs stay on the worker). The run subprocess captures into its own `RunOutputStore`; when the run ends it copies the captures off its cards, reports (so the device slot is freed and a cancel's grace covers only the copy), and then writes them to `<user-data>/agent-runs/<run_id>/outputs/` (one `torch.save` file per port and an index that also lists each port's type and shape), within `CODEFYUI_WORKER_OUTPUTS_WRITE_TIMEOUT_S` (new, 300 s, as set on the worker; a graceful agent stop waits for a write that long), which the agent serves afterwards through a CPU-only helper subprocess started on the first read; the agent process itself still never imports torch. Numpy scalars are saved as their Python values, and a damaged file fails only its own port's read. Every `/api/execution/outputs/*` read of such a run is forwarded over the worker's own `/ws/worker` connection (new frames `fetch_output`, `output_answer` in parts, `cancel_fetch`, `drop_outputs`; capability `record_outputs`) and answered with the same code a local run's reads use, so values, slices, previews, stats, steps, gradients and every 4xx are identical; stats are computed on the worker and cached on the control plane once the run has ended there. The worker holds its captures to the in-process store's limits (`CODEFYUI_RUN_OUTPUT_STORE_MAX_MB` as set on the worker, 20 runs, oldest first), and the control plane's own 20-run retention counts worker runs by id and tells the worker to drop the ones it evicts or deletes (`DELETE /api/runs/{id}`); a worker that is away is told when it reconnects, and a run evicted or deleted stays expired. A run takes its retention place only once it has started on the worker, gives it up when its worker no longer has it, and its cached stats go with it. `record_outputs` is refused for one-shot workers (the agent exits when the run ends). A read of a worker that is not connected answers 503 at once, naming it (the Inspector says the worker cannot be reached now and reads again later); no answer within `CODEFYUI_WORKER_OUTPUT_FETCH_TIMEOUT_S` (60 s) is 504, the agent stops a few seconds sooner, and a read the control plane gives up on is cancelled on the worker. After a restart of the control plane, a run adopted from its worker ([#793]) stays readable, and a finished worker run is found again from its record on its first read while the worker still holds it. A named worker whose agent does not list the capability is refused at submit. English and zh-TW. Runs on the control plane read their outputs exactly as before.
- **A worker's GPU can be shared by memory: runs declare a budget, share the card while their budgets fit, and are capped to it** ([#788]). The Workers panel sets each CUDA or MPS card of a worker to Exclusive (the default: one run at a time, as before) or Shared by memory (`PUT /api/workers/{id}/devices/{device}/policy`, stored in the new `worker_device_policies` table, migration 015). A run for a shared card declares `options.target.memory_gib` (per card); without it, the last CUDA peak of a succeeded run of the same graph on the same kind and number of devices times 1.2 is used (looked up by the new indexed `exec_runs.graph_hash` column, also migration 015) (`POST /api/runs/estimate` returns that suggestion, and the Queue on... dialog fills it in), and with neither the run is refused; a sweep or study is checked whole, with each child's budget derived, before any row is written, and a run queued while its card was Exclusive gets its default when the card is set to Shared or when a run of its graph reports a peak; a run admitted by its budget fails with the reason instead of starting on an agent that reconnected without the capability, and a run adopted after a restart ([#793]) holds its budget in the ledger again. The control plane keeps a ledger per card (total and free memory from the heartbeat, budgets reserved for runs assigned but not started, budgets of running runs) and admits a run when its budget plus the CUDA context the cap does not cover (`CODEFYUI_EXECUTION_CUDA_CONTEXT_MIB`, 768 MiB; 0 on MPS) is at most `min(free - reserved, total - reserved - running)`. A run for a named worker that does not fit is refused at once with the reason (`needs 12.0 GiB (+0.8 GiB CUDA context), cuda:1 on gpu-box has 6.3 GiB free (runs a1b2c3d4, c3d4e5f6)`, or that a run without a budget holds the card), unless `target.wait: true` or the worker is away; an `any` run waits unless its budget exceeds every card's total or `target.wait: false`; a waiting run says it waits for memory. The `assign` frame carries `memory_budgets` (capability `memory_budget`); the run subprocess calls `torch.cuda.set_per_process_memory_fraction` (MPS: `torch.mps.set_per_process_memory_fraction`) for each budgeted card before the run starts, and the agent sends `run_started` only then, with what was applied in `execution_facts.memory_limit`; a cap that cannot be set fails the run. A run that outgrows its budget runs out of memory alone. Worker-targeted runs record `graph_hash` and, when admitted by memory, `memory_budget` in `execution_facts`. The Runs panel adds a Budget column, and the Workers panel draws a shared card's memory (in use, reserved, room for a new budget) with the runs holding budgets. English and zh-TW. A card left Exclusive, and every run without a worker target, is admitted exactly as before.
- **The Queue on... dialog offers a static memory estimate for a graph no run has measured, labelled as an estimate** ([#794]). Without a measured peak of the same graph, the **Memory budget** field is filled with the parameter count of the graph's models, built on PyTorch's `meta` device in a thread with a time limit: every parameter at 4 bytes, each trainable one's gradient and optimizer state for a graph that trains (Adam 12 bytes more, SGD with momentum 8; RMSprop counts its momentum and `centered` buffers), autocast's half-precision weight copies, the activations of one forward pass on a `meta` input at the graph's batch size, 20% allocator reserve and 128 MiB of CUDA workspace; on the built-in training examples it came out 1.2 to 1.8 times the measured peak above 1 GiB. The dialog tags it **Estimate** (a measured one **Measured**) and lists the terms so they add up. The server never applies it on its own: only a measured peak is a server-side default, as before. Submitted as it is, the estimate goes with the run as a declared budget marked `target.memory_source: "estimate"`, and the Runs panel's Budget column marks it `est.` (a waiting run's current budget is `queued_budget` on the run row). An estimate below a measured peak of the same graph, at submit or while the run waits, is raised to that peak plus 20% and the run's reason and Budget cell say so; one raised past every card the run may use fails the run with that reason. The estimate is built only when there is no measured peak, in a daemon thread that is abandoned past its time limit, and only sizes set explicitly on data nodes decide its input shape. An estimate that had to skip or guess part of the graph (a model it cannot count, no input shape, an input size the graph does not give, no batch size) is shown as a **Rough estimate** with the reason and not offered. The history key is now a structural hash of the executable graph (`memory_estimate.structural_hash`: node types, the params that shape memory or pick the data, and the wiring with its topology, without ids, positions, display labels, seeds, `epochs`, `max_steps`, `lr` or loader workers, and with the params of node types only a worker knows), so a rerun with another seed or more epochs finds its peak. `POST /api/runs/estimate` adds `confidence`, `history` (up to five earlier peaks), `static_estimate_bytes`, `estimate_gib` and `static` (the breakdown). A run that runs out of memory under its budget says whether the budget was typed, measured or an estimate. The dialog explains a shared MPS card, which reports no memory total, instead of asking for a budget it cannot use, and notes a CUDA card that has not reported its memory yet. `memory_admission.HistoryBudgetSource` and `RunStore.last_peak_memory` are gone (`history_suggestion` and `peak_history` replace them), and `BudgetSource.suggest` takes the graph's `digest`. English and zh-TW. Nothing changes for a card left Exclusive or a run without a worker target.
- **One-shot workers for SLURM jobs and ssh commands.** `cdui agent start
  --one-shot` takes exactly one run, reports it and exits with a code a job
  script can read (`0` succeeded, `1` failed, cancelled or interrupted, `2`
  refused, `3` stopped before a run arrived, `4` could not start); `--run-id` takes one specific
  run. **Any available** never sends a run to a one-shot worker: a run
  reaches one by naming it or through the new one-shot pool
  (`"target": {"pool": "one-shot"}`, **Queue on... → A one-shot worker**),
  where it waits for one to appear and fails after
  `CODEFYUI_WORKER_ONE_SHOT_QUEUE_TIMEOUT_S` (24 hours). The Workers panel
  badges one-shot workers and links the run each took; a one-shot worker
  that left after its run reads **Offline**. A run on any worker started
  under a batch system's `CUDA_VISIBLE_DEVICES` now gets the card the
  system allocated instead of the card with the same index. The guide's new
  section has an `sbatch` script
  (`docs/docs/usage/remote-workers.md#one-shot-workers`). [#790]
- **A SLURM array needs one enrollment: one-shot agents started with
  `--instance` share a credential** ([#845]). `cdui agent start --one-shot
  --instance [ID]` registers the agent as `<name>.<ID>` under the
  credential of `<name>` (`ID` defaults to the SLURM array job and task id,
  else the job id, plus the step and process rank inside an `srun` step,
  else a random one), so every task of an array uses one
  stored credential and one user-data folder; tasks that start together
  with an enrollment token enroll once. Each instance is a one-shot worker
  of its own, and no instance can take another's name or run (its socket,
  its uploads, and its run after a control-plane restart are bound to the
  agent process; uploads for the credential's own worker are bound the
  same way). The credential's drain state, device admission policies
  and `<name>/<device>` queue caps apply to every instance; an instance
  never changes the credential's own entry, so its regular agent can stay
  connected beside them. The Workers panel lists the instances inside the
  credential's card, **Shared credential**: a card for each live one, a
  line (with Remove) for each that left; removing the credential revokes
  every instance and fails the runs queued for any of them. The folder a
  killed instance left is deleted by a later one after 24 hours. On a file
  system without file locks the agents go on unlocked, with a warning.
  Regular agents cannot use `--instance`. Also, an enrolled worker whose
  own last agent was one-shot is remembered as one (migration 016), so
  after a restart of the control plane a run naming it is timed by
  `CODEFYUI_WORKER_ONE_SHOT_QUEUE_TIMEOUT_S` before its next agent
  connects; a run naming an instance is always timed so. Arrays are fed
  through the one-shot pool.
- **A worker without the shared folder can keep its files in an S3 or MinIO bucket instead of on the control plane** ([#791]). With `CODEFYUI_S3_ENABLED=1`, a bucket (`CODEFYUI_S3_BUCKET`, `CODEFYUI_S3_ENDPOINT_URL`, `CODEFYUI_S3_PREFIX`, `CODEFYUI_S3_ADDRESSING_STYLE`) and the control plane's keys (`CODEFYUI_S3_ACCESS_KEY_ID`, `CODEFYUI_S3_SECRET_ACCESS_KEY`, held in memory only), the runs the transfer backend would serve go through the bucket when the worker's agent has boto3: the control plane puts each input there once as `inputs/<sha256>`, the worker downloads it and uploads what the run writes to `runs/<run id>/<kind>/<name>` (writer nodes' files under `runs/<run id>/output/`), and the control plane stores only the object keys (artifact rows with `backend: "s3"` and their bucket in a new `bucket` column, database migration 014, listed as `s3://<bucket>/<key>`, so a later change of bucket or prefix leaves earlier runs' files reachable). Workers get temporary STS credentials limited to their run's keys and renewed before they expire (`CODEFYUI_S3_CREDENTIALS=sts`, `CODEFYUI_S3_STS_DURATION_S`, `CODEFYUI_S3_STS_ROLE_ARN` for AWS), the control plane's own keys (`static`), or STS falling back to the own keys for 10 minutes after a refusal (`auto`, the default); they travel in the assignment and are kept in the agent's memory. **Download** in the Runs panel streams the object through the control plane, or redirects to a pre-signed URL with `CODEFYUI_S3_DOWNLOAD=presign`. Run retention and Delete remove the run's objects but `output/` and an interrupted run's `checkpoint/`, and abort its unfinished uploads; the docs give lifecycle rules for the rest. boto3 is optional (the `s3` extra); an agent without it gets the transfer backend, with a `storage_fallback` warning. Off by default: nothing changes for a run without a worker.

- **A restarted control plane takes over the runs still executing on its
  workers ([#793]).** A control plane killed or crashed mid-run used to mark
  every worker run `interrupted` at its next start, although the run kept
  going on the worker. Now each such run reads `disconnected` with a
  `worker_disconnected` warning saying the server restarted, holds its slots
  again and continues in the same event log once its worker reconnects (an
  SSH worker's tunnel is started again by the server); the agent's replay is
  deduplicated against the seq the control plane stores in
  `execution_facts.worker_resume` before every `ack`, after flushing the
  run's metrics. A worker that does not come back within
  `CODEFYUI_WORKER_RESUME_GRACE_S` ends the run `interrupted`, saying the
  server restarted. Local runs and queued rows are retired as before, a
  transfer run's uploads continue, an `s3` run's worker is issued new
  credentials when it reconnects (the bucket, prefix and input keys are kept
  in `execution_facts.worker_s3`), and a study keeps an adopted child as an
  active one. Rows started by 3.1.0, which recorded no resume point, are
  retired as before.
- **Studies enforce their budgets on the server and halt, with every result
  kept, when one runs out** ([#343]). `budget.max_run_seconds` stops a child
  that executes longer (its repetition ends `timed_out`, a result like
  `failed`) and `budget.max_active_seconds` caps the summed execution time
  of all children; both are enforced by a timer with nobody watching. A
  study that uses up `max_runs` or `max_active_seconds` becomes `halted`
  (before, a used-up `max_runs` ended `failed`): `halt` names the budget,
  its limit and what was used, `budget_usage` reports every budget, and
  `POST /api/studies/{id}/resume` takes a raised `budget` (a resume whose
  budget is still used up is a `409`). Cancel and resume accept
  `expected_revision`, and `GET /api/studies/{id}/variants/{index}/graph`
  returns a variant's graph. Migration 018 (017 is reserved for #344).
- **A Studies panel lists every study and follows one from any browser**
  ([#343]). **Studies** in the Runs panel opens it: status, owner, progress,
  the budget and what it has used, rankings with exact ties labelled, each
  repetition's attempts with a link to its run, the event log, Cancel and
  Resume, and a budget form that resumes a halted study.
- **Plugins can submit durable studies under their own id:
  `/api/plugins/{plugin_id}/jobs`** ([#343]). A job of kind `study` is a
  study owned by the plugin, submitted with a required idempotency key
  scoped to the plugin, listed and controlled only through that plugin's
  routes (and in `/api/studies` and the Studies panel). Graph Copilot can
  delegate its experiments to it; that change belongs to the plugin's
  repository.
- **The `eval` pack scores free text with BLEU and ROUGE-L, and evaluates visual question answering** ([#139]). `Eval-BLEU` is corpus BLEU as `sacrebleu.corpus_bleu` computes it (tokenizers `13a`, `zh`, `char`, `none`; sacrebleu's four smoothing methods; the signature is recorded), and `Eval-ROUGE-L` is the mean of `rouge_score`'s ROUGE-L over the counted rows (F-measure, precision or recall; tokenizers `rouge`, `char`, `whitespace`). The pack computes both itself, so installing it adds no package; tests compare every value with sacrebleu and rouge-score, which the backend's `dev` extra now installs for the tests only. `Eval-JSONLDataset` reads an image per item through the new `image_field` (a path inside the JSONL file's folder), hashes it into the item and adds `images_sha256` to the set's identity; `Eval-BatchInference` gains `task = vqa` for answer-vocabulary models such as ViLT, whose rows record `image` and `image_sha256` and whose `input_hash` covers the image. A second example, **VQA eval skeleton**, runs ViLT over 12 questions about 7 bundled drawings (exact match 0.5000, top-3 accuracy 0.8333); CI runs it end to end offline with a stand-in model. The new docs page **Build Your Own Eval Pipeline** walks through an evaluation on your own data.
- **`Eval-BatchInference` can take its generation settings from the model** ([#139]). `generation_config = model` reads `do_sample`, `temperature`, `top_p`, `top_k` and `repetition_penalty` from the model's `generation_config`; the default, `node`, keeps the node's own settings, so saved graphs run as before. A new `repetition_penalty` (default 1.0, off) applies transformers' rule, and greedy decoding with it matches `model.generate`. The table records the settings that ran and the ones the model suggests.

### Changed

- **A study that uses up `budget.max_runs` now ends `halted`, not `failed`**
  ([#343]). It keeps every completed repetition and its ranking so far, and
  `POST /api/studies/{id}/resume` with a raised `max_runs` continues it; a
  `failed` study still means the study itself could not go on.
- **The remote-workers guide shows `CODEFYUI_RELEASE_TAG=<version>` instead of a pinned 3.0.2** ([#841]).
- **The queue reasons and worker messages of memory admission, one-shot workers, S3 storage and adoption after a restart carry codes too** ([#841], [#788], [#790], [#791], [#793], [#794]). A run waiting for memory on a shared card (`memory_wait`, with each card's reason coded), for a budget (`memory_no_budget`), for a one-shot worker (`one_shot_start`, `one_shot_taken`, `one_shot_run_id`, `one_shot_pool`) or with a raised estimate (`budget_raised`, or `params.raised` beside another reason) gets a `queue_reason_code`; an adopted run's warnings (`worker_adopted`, `worker_lost_after_restart`, the reason `no_reconnect_after_restart`), a shutdown while a run waits for its worker (`shutdown_not_connected`), an S3 upload failure (`worker_s3_transfer_failed`) and the S3 fallback warning (`worker_storage_fallback`) carry `code` / `params`. The Runs panel words them in English and zh-TW; the English texts are unchanged.

### Fixed

- **A worker's node catalog could be compared against a stale catalog** ([#863]). `node_catalog` cached its result in a module global keyed by `id(registry)` and the registry's generation; a registry created after another one was garbage-collected could get the same address and generation and read the dead registry's catalog, which made `test_the_catalog_hash_does_not_depend_on_this_machines_devices` fail intermittently on CI. The cache now lives on the registry instance.
- **A worker run cancelled while its subprocess is still starting now ends
  on Windows too.** A spawned run subprocess on Windows takes over its pipe
  ends only once it has started, so one stopped before that (a cancel with
  no grace, or one whose grace ran out during the torch import) left the
  agent waiting for the end of a pipe that never came: the run never
  reported `run_finished`, its device slot stayed taken, and a one-shot
  agent whose only run it was never exited. The agent now watches the
  process as well as its pipe, so such a run ends `interrupted` within
  seconds on every OS. [#856]
- **Two workers that offer the same GPU no longer run two runs on it at a limit of 1** ([#842]). Two agents on one GPU server (an SSH worker and an enrolled agent, say) each counted the card as a slot of its own, so two `any` CUDA runs started on the one card at once. Cards are now matched by the UUID each agent reports, whatever number it gives the card (another `CUDA_VISIBLE_DEVICES`, a SLURM allocation), and the server's own card, CPU and Apple GPU join a same-host worker's: the runs through every offerer count against one budget, under the smallest limit among the offerers that are online. This replaces the same-host aliasing of 3.1.0, so one rule covers both cases: a same-host worker's card still takes this server's limit (`cuda:0=2` raises it, as before) unless the worker has a `<worker>/<device>` override of its own, which can only lower it; an override the rule lowers is logged when a worker connects. Two agents that report one machine id also share that machine's CPU and Apple GPU. A card shared by memory keeps one ledger and admits by memory only while every online worker offering it is set to share it. A run adopted after a restart records its card, so the card stays full for the other offerers until its worker is back. The Workers panel says "Same physical card as ...", names the offerer whose limit applies, and says when the offerers disagree on the policy; `GET /api/workers` lists them as `same_card` and `slots.limited_by`. A card reported without a UUID keeps a slot of its own, as before.
- **`VectorIndex.save` writes a whole index or leaves the old one** ([#139]). It wrote into the destination directly, so an interrupted save destroyed the previous index; it now writes a pid-named scratch file beside it and replaces the destination when the write is complete, retrying for a moment while Windows holds the old file open ([#488]). Nothing in a released graph calls `save` yet.
- **An SSH worker stops retrying what a retry cannot fix, and a removed worker's agent stops instead of retrying forever** ([#840]). An SSH worker whose host key does not verify, or whose `cdui` path the remote shell cannot run in the session (exit 127 / 126), now stops at once with the reason and a **Retry** button, instead of retrying every minute. A refused login (`Permission denied`) or a host name that does not resolve can heal by itself (an ssh-agent unlocked later, a network coming up), so it is still retried with the usual backoff, the card says why, and the retries stop only once it has lasted 10 minutes without a break. **Retry** is shown on every failed tunnel and tries again at once, also during a backoff, and leaves a Drain set on the worker in place. A new SSH worker whose host fails before the session starts is now backed off as usual (2 s doubling to a minute) instead of retried every 2 s. **Recent ssh output** holds the last attempt's lines instead of the same line once per attempt, and no remote agent pid is shown for an agent that never started. An agent whose worker credential this server revoked (the worker was removed or re-keyed) is told so with the 401 (`X-CodefyUI-Refusal: credential_revoked`) and now logs why and exits with status 2 instead of retrying; any other 401 (another control plane or database answering at the address, a proxy, a session token from before a server restart) is still retried, with advice for the kind of token, and an SSH worker still restarts its agent with a fresh enrollment. The server remembers the credentials it revoked since it started, so such an attempt is listed under **Refused connections** with its worker's name, at most once an hour per credential. The SSH failure reasons are read from ssh's own lines only, so a remote program's "Permission denied (os error 13)" is not taken for a refused login, and a session that wrote nothing reports how ssh exited. Worker device lists name the CPU by its brand (`Apple M3`, `AMD Ryzen 9 9950X 16-Core Processor`) instead of `arm` / `x86_64`, and MPS as `mps:0`, as this server does.
- **The Workers panel, Add worker and Queue on... say what they will do, and offer only what applies** ([#840]). Removing a worker (connected or not; for an SSH worker it also deletes the entry and its remote state), deleting an SSH worker and disabling an SSH worker with runs on it each take a second press, and the card says first what that press does; a pressed Disable starts over when the entry changes under it (Disable's tooltip also said a run still on the worker ends `interrupted`; one that stops within its 10 s grace ends `cancelled`). A disabled SSH worker reads **Disabled** instead of **Disconnected**, in the panel and in **Queue on...** (each worker in `GET /api/workers` now says `ssh_enabled`), and no longer offers Drain / Undrain. **Re-key** is offered only to a worker with an enrolled credential of its own (not a same-host agent on the session token, not an SSH worker) and opens under its own title without the mode switch. A worker with a degraded reason says why (a late heartbeat, different node types), also while it is draining, and a worker that is away marks its memory figures as last seen. Device memory reads in GiB, as in the toolbar. On a server that listens on `127.0.0.1` only, Add worker opens on **Over SSH**, and **Another machine** no longer ends on an empty "Use an address the worker can reach:". The SSH form checks the worker name before sending it, in the page's language, and the server quotes a refused or reserved name as typed rather than lower-cased, in the same words for the SSH form and for `/api/workers/enroll`. **Queue on...** lists a disconnected worker (the run waits for it, as the server already accepted), starts a GPU worker and **Any available** on an accelerator (one a worker that takes runs offers) rather than the Settings device of this server, and with no worker says so with a link to add one; **New sweep** does the same. In zh-TW the Runs table's worker column reads 執行位置 and the dialog's token list 已發出的 token.
- **A run's devices are checked against this server, a device fallback shows in the run log, and node device fields show what they hold** ([#839]). `options.target` `{"worker": "local", "devices": [...]}` naming a device this server does not have (`cuda:0` on a Mac) is refused with `400` (`this server does not offer cuda:0 (it offers cpu, mps:0)`), as a worker's is; it used to run on the CPU while its row named `cuda:0`. A run without `target.devices` keeps its fallback (`device: cuda` on a machine without CUDA still runs on the CPU), and that fallback, or a node whose `device` names a device the machine lacks, is now recorded before any node runs as a `run_warning` of kind `device_fallback`, which the Runs panel shows in its language (the payload carries a `code` and `params`, as [#841]'s worker messages do); on a worker the sentence is in the run's own card names (`Node train (TrainingLoop) is set to device cuda:1; this run has 1 card (cuda:0 = the worker's cuda:1), so when it executes, it runs on cuda:0.`). The check reads the node list the run executes (bypassed nodes and a graph that does not validate warn about nothing), the server still logs each fallback once, and a run with no fallback emits nothing new. `cdui agent start --foreground` (what an SSH worker runs) now works in the install's `backend/` directory, as the server and the background agent do, and its run subprocesses with it; a relative path setting given at start (`CODEFYUI_MODELS_DIR=models`, any path-typed setting) keeps naming the directory it was started in. So a bundled sample such as `data/samples/iris.csv` is read from the worker's own install on a worker without the `data` mount; an agent started over SSH used to look for it in the home directory and fail with `CSVReader: file not found`. A node's `device` field shows a stored value this server does not list (`cuda:0` imported on a Mac) instead of `auto`, with a note that a run here falls back, and offers the in-run names a worker run's device set gives (`cuda:0` up to the most cards any known worker has) under **Inside a run's device set**, so a node can be pinned to a card of a worker run from a control plane without one; a stored `cuda:0` on a one-card server is its `cuda`, and a stored `mps:0` its `mps`. English and zh-TW.
- **A sweep variant's Final metrics show the objective's branch** ([#841]). On a graph that trains two models side by side (the Weight decay example), a sweep of one branch's `lr` ranked by that branch's `train_loss` showed the other branch's `lr 0.01` and loss for every variant: `final_metrics` was the Runs table's run-wide summary, which collapses a name several nodes log into the last one written. `GET /api/sweeps/{id}` still lists every series the run logged, and a name the objective's node logged (the node the sweep names, or the only producer of a name-only objective once harvested) now shows that node's value; the new `final_metrics_node_id` names it, and is `null` for an unharvested name-only variant, a run-level objective and an ambiguous one. A study attempt's `final_metrics` work the same way. When a named node ranked nothing, the objective warning also says which nodes did log the metric, and that the named node's own last value was not finite when it diverged. The objective itself, the ranking and `GET /api/runs` are unchanged.
- **An `any` run waiting behind a draining worker says so** ([#841]). It showed no reason while a run naming the same worker showed "worker X is draining"; it now reads `waiting for a worker that offers cuda: X is draining` (and names draining and `any`-skipped workers together when both block it).
- **The Runs panel words queue reasons and worker run errors in the panel's language, and lays the table out without cutting them** ([#841]). Every `GET /api/runs` row adds `queue_reason_code` and `queue_reason_params` beside the English `queue_reason`, which the API and the CLI keep; the panel words the code in English or Traditional Chinese. A worker run's warnings and error ("worker X went away: ...", "worker X disconnected (...)", a removed, deleted, stopped or re-keyed worker) keep their English text and add `code` and `params` the same way: on the `run_warning` and `execution_error` payloads of worker runs, and on the row as `execution_facts.error_reason` (a queued run that never started keeps it on its `execution_error` event only, so a missing facts document still means "not recorded"). The error of a run whose reconnected worker no longer reports it reads `after reconnecting it did not report this run as still running` instead of naming the `run_alive` frame. The reason sits on a line of its own under the row instead of being cut to a dozen characters in the Worker cell, the Status column fits DISCONNECTED, a queued run's place reads `Any queue #N` for an `any` run (a run naming a worker and an `any` run wait in different lines), with the queue on hover, a final loss below 0.001 is shown in scientific notation, the metric legend and the event log show whole node ids, and the event log says it is loading until its first page arrives (and why it is empty when that page fails). The memory tooltip of a worker run no longer says it shares the server process. The zh-TW Remove tooltip spells the status as the chip does.
- **The New sweep dialog keeps its layout and tells two branches' parameters apart** ([#841]). The target picker renders as it does in Queue on... (the dialog's own field styles no longer reach it; the device radios and checkboxes had stretched to the dialog's width), the header and the Start button stay in view while the body scrolls, and each parameter is named with its node's id (`Optimizer (opt-plain) · lr`), as the Objective node list already was; sweep table columns add the id when two would read the same.
- **The canvas toolbar no longer wraps to a second row at 1440 px when a run completes** ([#841]). The status label is at least as wide as `Completed`, and the device list is 1 rem narrower. A queued run's label (its place and device) is shown whole: on a window wide enough for a one-row toolbar the device list narrows while the run waits in a device queue. A canvas run waiting for another run reads `Queued (waiting for a run)`, which is what it does (a run with a fixed seed never runs alongside another), instead of `Queued (waiting for a seeded run)`.

### Internal

- **The design of the control-plane / worker split is documented in a new Execution Design Notes page** ([#764]). `docs/docs/advanced/execution-design.md` (en + zh-TW) records the six invariants with the reason for each, the decisions with the alternatives they ruled out (the control plane in the server process, the canvas kept local, workers that dial out, one subprocess per run, memory admission on shared cards, one-shot workers, DDP over a `FileStore` on loopback, the fingerprint / provenance split, server-enforced study budgets and plugin jobs), the dated decision log moved from Execution Architecture, and the questions still open. Execution Architecture and the API reference now list every `options.target` key (`pool`, `memory_gib`, `memory_source`, `wait`), the Wave 12 features in the status note, and that a restarted control plane loads enrolled workers as `offline`.

- **The Linux pytest jobs get 30 minutes instead of 20** ([#764]). The suite runs 13-20 minutes on `ubuntu-latest` depending on the runner, and the Wave D and studies tests added about a minute, so green runs were being cancelled at the cap with no failing test.

## [3.1.1] — 2026-10-17

Fixes a data-loss bug in 3.1.0's transfer backend: on a worker without a
shared folder, checkpoint file names were cut at 48 characters, so a later
checkpoint could overwrite an earlier one (epoch 100 replaced epoch 10).
Names now arrive whole. Checkpoints 3.1.0 already overwrote cannot be
recovered; runs on this server or on workers with a shared folder were not
affected.

### Fixed

- **A worker without a shared folder no longer overwrites one checkpoint with another** ([#838]). The transfer backend cut every received file name at 48 characters, the cap meant for one run or node id. A periodic checkpoint is named `<run id>-<node id>-e<epoch>.pt`, so with a 32-character run id the name lost its extension and the end of its epoch stamp: epoch 100 came back as `-e10` and replaced the epoch-10 file, and both artifact rows downloaded epoch 100. Received names now map one to one to stored names: a name that is already safe and at most 128 characters (240 bytes) is kept whole, and any other name (one with spaces or other unsafe characters, or a longer one) is cleaned and gets a short hash of the name as sent before its extension; a long one is shortened in the middle, keeping its start (`events.out.tfevents.` for TensorBoard), the end with the epoch stamp, and the extension. So the same name sent again replaces its file (a retry, or a file that grew), as before, and two names, or two folders, never share one. On Windows the last name is shortened further to keep the whole path within 259 characters, and a path that still cannot fit is refused with HTTP 400, which the worker reports as a failed upload at once instead of retrying. This covers TensorBoard event files and writer outputs (`ModelSaver`, `ImageWriter`) as well. Rows recorded by 3.1.0 keep downloading the file they name; a checkpoint 3.1.0 already overwrote cannot be recovered.

## [3.1.0] — 2026-10-17

3.1.0 lets a run choose where it executes: in the server as before, on one or
more GPUs of a multi-GPU machine, or on a worker agent on another machine
(`cdui agent start`), enrolled from the new Workers panel or started by the
server itself over SSH. Worker runs execute in a subprocess of their own, so
a run that crashes takes no other run with it; they survive a dropped
connection for up to five minutes, and runs that read uploads or write files
work on workers with or without a shared filesystem. A run with no target
executes exactly as in 3.0.2, and the exported Python script is unchanged; a
new `single-node-parity` CI check holds both to that. New guides:
`docs/docs/usage/multi-gpu.md`, `docs/docs/usage/remote-workers.md` and
`docs/docs/advanced/execution-architecture.md`.

### Added

- **Runs accept a `target` option and record where they execute** ([#769]). `POST /api/runs` takes `options.target` as `{"worker": "local", "devices": ["cuda:0", "cuda:1"]}`, and `cdui run` sends it with `--target NAME` and `--devices cuda:0,cuda:1` and prints a Target line. Only `local` (this server) is accepted for now; another worker name, or `any`, is refused with `400` until remote workers arrive. `devices` must list concrete devices of one kind (`cpu`, `cuda:N`, `mps:N`) with no duplicates; its first entry becomes the run's device when `device` is omitted, `auto`, or only the kind (`cuda` with `["cuda:1"]` runs on `cuda:1`), and any other `device` that differs is refused. Run rows gain `worker_id` (`local`, also for runs from before this change) and `devices` (the requested list, or `null`). In this release only the first device is used, to queue and to execute; the rest is recorded as asked and not checked. `cdui run` no longer accepts abbreviated flags other than `--dev` for `--device`. A run submitted without `target` stores the same options, joins the same queue and emits the same events as before.
- **The device dropdowns show each accelerator's free and total memory** ([#767]). `GET /api/system/devices` adds `"memory": {"total_bytes", "free_bytes", "source"}` (or `null`) to every device, read by the new `core/resources.probe_devices()`: NVML for NVIDIA cards (matched to PyTorch's devices by UUID), PyTorch for ROCm and for any card NVML cannot describe (total only, unless this process has already initialised CUDA), `torch.mps` for Apple MPS (free capped by available system RAM), and `psutil` for CPU. The device rows of the Settings and toolbar selects append `free / total GiB` to accelerators; sentences that name a device do not. Display only; nothing admits or refuses a run by it. `nvidia-ml-py` is a new regular dependency, so the worker agent sees NVIDIA cards without importing torch: `probe_devices(allow_torch=False)` never imports torch.
- **Runs record their device memory, and the Runs panel shows it** ([#770]). When a run that executed finishes, with any outcome, its `execution_facts` gains `peak_memory`. For CUDA, each card the server process holds memory on (the run's card first, so a node pinned to another card counts) gets the allocator's `allocated_bytes` and `reserved_bytes` high-water marks for the run. For MPS, `held_bytes` is what the driver holds at the end, cache included; MPS has no peak counter, so it is not a peak. A CPU run lists the cards its nodes used the same way; a run with no card in use, or a server where CUDA was never initialised, records `null`; a run whose executor failed without reporting records nothing. Every entry carries `exact: false` because runs inside the server process share one CUDA context. A run resets the process-wide peak counters only when no other in-process run is on that card; otherwise it leaves them alone and marks the card `shared: true`. Measuring never initialises CUDA and never imports torch. The run's detail header shows "Peak memory 6.2 GB" (CUDA) or "Memory held at end 3.0 GB" (MPS), with every device on hover. A run on a worker executes alone in its child process, so its CUDA entries are `exact: true` and never `shared` (the child resets the counters unconditionally). The event sequence of a run is unchanged.
- **`cdui agent start` runs a worker agent that executes each assigned run in a subprocess of its own** ([#771]). The agent dials the control plane's `/ws/worker` (it never listens on a port), says `hello`, sends a heartbeat every 10 s, and starts one `spawn` subprocess per assignment with the assigned CUDA cards as `CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER=PCI_BUS_ID`. The subprocess runs the same `InProcessExecutor` with sinks that write to a pipe, so its events are byte-identical to a local run's. A crash is reported as a failed run with the exit code and the last 4 KB of output; a cancel is cooperative first, then `terminate()` after `grace_s` and `kill()` 5 s later. The agent process never imports PyTorch, and the run subprocess never opens the database. `cdui agent stop` stops a background agent. The frames both ends speak are defined once in `app/core/worker_protocol.py`. A run sees only its assigned GPUs (none for a CPU or MPS run), and the subprocess caps event payloads with the control plane's own policy, which moved from `run_service` to `run_events` (re-exported). Same-host mode only, and nothing sends work to an agent until the control-plane side lands ([#772]).
- **A run can execute on a worker agent: `target.worker` names a connected `cdui agent`, or `any`** ([#772]). The server accepts agents on `WS /ws/worker` (same host and session token in this release), keeps them in a worker registry with their devices and heartbeats, and lists them at `GET /api/workers`; `POST /api/workers/{id}/drain` and `/undrain` stop and resume new runs on one. A run whose target names a worker is refused at submit unless that worker is connected and offers the device; it waits in the queue `<worker>/<device>` for a free slot on that worker (per-device caps as here), executes there, and reports the same events as a local run, with `worker_id`, `devices` and `queue_key` recording where it ran. `any` tries the connected workers first and this server last. Stop reaches the worker; a worker that disconnects or misses three heartbeats ends its runs `interrupted` with a `worker_disconnected` warning. `record_outputs` and the interactive lane stay on this server. A run without a target is unchanged.
- **A run given several GPUs sees them as `cuda:0..N-1` in the order they were listed, and records the mapping** ([#774]). The worker agent passes a run's device set to its subprocess as `CUDA_VISIBLE_DEVICES` in the order the assignment lists it, so with `["cuda:2", "cuda:0"]` the run's `cuda:0` is the machine's `cuda:2` and a node pinned to `cuda:1` runs on the machine's `cuda:0`. Node `device` values are not rewritten. `run_started` now carries an `execution_facts` patch with `visible_devices` (the `CUDA_VISIBLE_DEVICES` string as set, `""` for a CPU or MPS run) and `device_aliases` (physical card to in-run name); the control plane merges it once it executes runs on workers ([#772]). `execution_facts.schema_version` is now 2, covering these keys and `peak_memory` ([#770]). The agent refuses an assignment whose set lists a card twice or whose `device` is not the set's first entry. The description every node `device` parameter shows now says this instead of "a graph runs on one device", in English and zh-TW. A frontend helper `aliasForDevice` gives the in-run name of a card for the submit dialog ([#775]).
- **A Workers panel lists the worker agents, their devices and their runs, with Drain / Undrain** ([#776]). It opens from Settings -> Execution (Workers, Manage) and from the Runs panel header (Workers), and reads `GET /api/workers` every 5 s while open. Each worker shows its status (online, degraded, disconnected, draining), its version and whether it matches this server's, the first 12 characters of its environment digest (all of it on hover), its mount labels and the age of its last heartbeat; each device shows its free and total memory from the heartbeat and, once the server reports them, its slots taken / limit. The ids of the runs a worker is executing are links that close the panel and open the run in the Runs tab. Drain and Undrain call `POST /api/workers/{id}/drain|undrain`. Add worker opens a dialog with the same-host `cdui agent start` command, its options and `cdui agent stop`. English and zh-TW.
- **Run queue limits apply per device slot on each worker, a device-set run holds and reserves every card of its set, and a worker on the same machine shares this server's slots for the same physical cards** ([#773]). `CODEFYUI_RUN_QUEUE_MAX_CONCURRENT` accepts `<worker>/<device>=N` (`gpu-box-1/cuda:0=2`) next to the bare `device=N`, which keeps meaning this server only (`local/<device>` is the same, validated); a malformed entry is skipped with a warning. A run with `target.devices` (here or on a named worker) starts only when every device of the set has a free slot and releases them all at once; while it waits at the front of its queue its cards are reserved, so steady traffic on one of them cannot starve it (a reserved free card may idle until the rest free up). On this server it still executes on the first device. A worker is on the same machine when its `hello` carries the server's own machine id (a digest of `/etc/machine-id`, the macOS hardware UUID or the Windows machine GUID; loopback alone does not count); its CPU, `mps:0` and every CUDA card whose UUID matches one of this server's (agents now report each card's NVML UUID) then share this server's slot and limit, so a local run and a worker run no longer both get one card under a limit of 1, and a `<worker>/<device>` override for such a card is ignored with a warning. `GET /api/workers` adds `slots: {"limit", "taken"}` and `shared_with` to every device, `same_host` to every worker, and a `local` entry describing this server's devices. Runs without a target are unchanged.
- **Sweeps and studies pass `options.target` to every child, so `target: any` spreads them over free (worker, device) slots** ([#777]). `POST /api/sweeps` and `POST /api/studies` hand the target to each variant or child as they already hand `device`. With `"target": {"worker": "any"}` and no `devices`, each child takes the next free slot of the parent's device kind on any connected worker, this server last, so a 4-variant sweep on two agents with one card each runs two variants at once. Seeded children on workers run side by side, because each executes in a subprocess with random state of its own; seeded runs on this server still run one at a time, and the docs now say "alone in its process". A study's `max_parallel_runs` therefore runs that many children at once when workers have free cards. A target the run service would refuse for a single run (a worker name this server has not seen since it started, a device nobody offers, `record_outputs` on a worker) now refuses the sweep or study with `400` before any row is written, instead of failing it at the first child; a study retry with the same idempotency key returns the existing study (or `409`) before that check. One submit rule now covers single runs, sweeps and studies: a run for a worker that connected and is away now is queued with `queue_reason` "waiting for worker X to reconnect" instead of being refused ([#772] refused it), and `any` likewise queues for a device only an away worker offers, so a worker dropping out halfway through a sweep's or study's submissions no longer fails it. `GET /api/studies/{id}` adds `worker_id`, `devices` and `queue_key` to each attempt whose run exists. `GET /api/sweeps/{id}` adds `worker_id`, `devices` and `queue_key` to each variant whose run exists. In the web UI, **New sweep** offers the **Queue on...** dialog's target picker (This server, a connected worker with a device set, or Any available with a device kind); it starts on This server and the tab's device (`auto` included), and left there it sends the sweep as before, with no target. The sweep view adds **Worker** and **Devices** columns per variant, worded as in the Runs list. The New sweep dialog now loads in a chunk of its own, and its picker is a shared `TargetSelector` that Queue on... uses too. A dialog or panel chunk that fails to load (New sweep, Queue on..., Workers, Add worker) now shows an error toast and can be opened again, instead of the crash screen. English and zh-TW. A sweep or study without a target behaves as before.
- **The toolbar can queue the graph on this server, a worker or any of them, and the Runs panel shows where each run executes** ([#775]). A caret beside Run opens a menu with "Queue on...", a dialog that submits the active tab's graph through `POST /api/runs` as `cdui run` does. Target lists This server, every connected worker from `GET /api/workers` with its status and devices (a draining one disabled), and Any available once a worker is connected. Devices is one device for This server, a set of one kind for a worker, kept in the order the worker lists its devices so the run's device (the first) and each CUDA card's in-run name (`cuda:2 -> cuda:0 in this run`, shown as cards are ticked) never depend on click order, and a kind (CPU, CUDA GPU, Apple MPS) for Any available; it starts on the graph's device as the target has it, else the first accelerator. Name, seed, deterministic algorithms and record node outputs start from the tab's settings; a blank seed is sent as `seed: null` (an unseeded run) and anything but a whole number up to 4294967295 is refused in the dialog; record node outputs is disabled for a worker or Any available, which the server refuses until [#789]. A refusal is shown in the dialog; a submitted run closes it, opens the Runs tab with its detail, and raises a "Queued <name>" toast whose Show button opens it again, so the dialog never offers a second submit of the same run. The Runs panel gains a Worker column (`local` reads "This server") and shows the device set, with each card's in-run name on hover, in a Devices column that replaces Device; a queued run also shows why it waits (`queue_reason`). Run itself is unchanged: the canvas run is interactive and stays on this server.
- **A worker agent on another machine enrolls with a one-time token from the Workers panel and reconnects with a credential of its own** ([#780]). Add worker opens on a new "Another machine" tab: pick a lifetime (24 h by default) and a number of uses (1), press Generate token, and copy `cdui agent start --control <url> --token abcdef.0123456789abcdef`; the URL is the address the page uses, editable, with the server's LAN addresses offered when the page is on `127.0.0.1`, and a note when the server listens on loopback only (`cdui start --host 0.0.0.0` is needed, plus `CODEFYUI_EXTRA_ALLOWED_HOSTS` for a hostname). The tokens issued are listed with Revoke / Delete; expired and used ones stay listed until deleted. The agent trades the token at `POST /api/workers/enroll` (no session token, rate-limited per client address) for a worker token, stores it in `<user-data>/agent/<host>-<port>.token` (0600), and every later `cdui agent start --control <url>` reuses it; `cdui agent forget <url>` deletes it. `/ws/worker` now accepts a worker token from any peer and the session token from loopback peers only; a worker token's `hello` must use its own name, a connection replaces a live one only when it authenticated the same way, a worker counts as same-host only from loopback with this machine's id, and the agent sends its token in the `X-CodefyUI-Token` header instead of the URL (which uvicorn logs). Enrolled workers are stored in the new `workers` and `worker_enrollments` tables (sha256 hashes only, migration 009), known after a server restart as `offline` (last heartbeat "never" until first seen) so runs can target them, also from Queue on..., and queue. The Workers panel gains Remove, which revokes the credential, disconnects the worker, forgets it and fails the runs queued for it (a connected one asks for a second press), and Re-key: an enrolled name (or one a live same-host agent holds) can only be enrolled again with a token bound to it (`409` otherwise), which invalidates the old credential. `enroll` and `enrollments` are reserved worker names. Plain-HTTP enrollment and worker connections from another machine log a warning. Nothing changes without an enrolled worker.
- **A worker's runs survive a dropped connection: they wait `disconnected` for up to 5 minutes and carry on when the worker is back** ([#783]). The agent writes every frame of a run to `agent-runs/<run id>/spool.jsonl` before sending it; the control plane acknowledges frames once recorded (`ack`, every 64 frames or 1 s), and the agent keeps only the rest, compacting the file once the acknowledged part is 4 MB or half of it. When the connection closes or three heartbeats are missed, the run's status becomes `disconnected` (a new active status, with a `run_warning` of kind `worker_disconnected`) and it keeps its slots. A reconnect within `CODEFYUI_WORKER_RESUME_GRACE_S` (default 300; `0` restores the old behaviour) sends `run_alive` and replays every unacknowledged frame in order; duplicates are dropped by `seq`, a gap is logged, and the run returns to `running` with a `worker_reconnected` warning. After the grace the run ends `interrupted` and frees its slots; a run the worker still reports in `run_alive` or a heartbeat that nothing here tracks is told to stop at once (`cancel`, `grace_s` 0; a run this server finished in the last 60 s is exempt). A late `run_finished` is recorded as `execution_facts.late_result` (also `late_result` on `GET /api/runs/{id}`) without changing the status or the event log. Any frame from a worker counts as a heartbeat, and the agent keeps heartbeating during a replay; `welcome` is sent before the worker can receive anything else. A long replay pauses reading the worker's socket while a run's inbox is past 10,000 frames. `GET /api/runs` and `GET /api/runs/{id}` add `worker_status`; the Runs panel has a Disconnected chip and filter and shows "worker disconnected 00:42 ago" (en and zh-TW); `cdui run --wait` keeps waiting through it. Plugins see a `disconnected` run as `running`. The worker protocol is version 2.
- **Worker storage mounts: runs that read uploads or write checkpoints go only to workers that share this server's data folder** ([#782]). `cdui agent start --mount data=<path>` (repeatable, saved in `agent.json` in the user-data directory; `--mount data=` removes one) declares a shared folder under a label, sent in `hello.mounts` and shown by `GET /api/workers`; this server's data folder (the project directory with `--project`) is the label `data`, set by `CODEFYUI_MOUNT_LABEL`, and `GET /api/workers` reports it under `local.mounts`. A run that targets a worker is checked at submit for what it needs (`core/run_needs.py`: upload fields, CheckpointSaver, ModelSaver, ImageWriter, VideoWrite, a TrainingLoop with `checkpoint_every`, `checkpoint_every_steps` or `tensorboard`, readers of paths in the data folder; downloads into a node's own cache do not count). Such a run is refused on a named worker without the mount (``worker gpu-box-1 has no `data` mount; ...``), `any` skips those workers, and a worker on this machine holds the label without `--mount`, uses this server's data folders as configured and records its files as local rows. A saved mount whose folder is missing is offered once it appears (re-checked at every heartbeat), and `--mount` exits with code 1 while a background agent runs. The run subprocess derives its data folders from the mount path, and the files it records there are stored relative to the mount: `exec_run_artifacts` gains `backend` (`local` or `mount`), `mount_label` and `worker_id` (migration 010), and `GET /api/runs/{id}/artifacts` returns this server's path for a mount row (`null` when this server does not hold its mount; the Runs panel then names it by label) plus `backend`, `mount_label`, `relative_path` and `worker_id`. Retention deletes a mount row's checkpoint at this server's path. A run without a target, and every row written before, behaves as before.
- **A worker agent verifies the control plane's TLS certificate, can pin a self-signed one, and the Workers panel marks plain-HTTP workers** ([#786]). Over `https` the agent checks the certificate for the enrollment request and every `wss` connection through one verifier. By default this machine's CAs decide (certificate authority and host name) and nothing is recorded, so a renewal with a new key keeps working. `cdui agent start --ca-fingerprint sha256:<hex>` instead pins the SHA-256 of the server (leaf) certificate's public key (SubjectPublicKeyInfo, as `kubeadm`'s `--discovery-token-ca-cert-hash` does; a CA key in the chain never matches): the CA and host name are not checked, so a self-signed certificate works, and a different key is refused before the token is sent, with both fingerprints printed, ending the agent with exit code 2. The pin is recorded in the credential file (`ca_fingerprint`) so later starts keep it; `--ca-fingerprint <new>` replaces it and keeps the worker credential, and `cdui agent forget` drops both; a malformed stored value is logged, naming the file, and ignored without losing the credential. Without a pin, a certificate the CAs reject is logged as an error with its cause (the first time with the fingerprint to pin) and retried with the usual backoff. Plain `http://` to another machine prints one warning at start ("secrets in every assignment travel unencrypted"); loopback addresses, such as an SSH tunnel's local end, do not. `GET /api/workers` adds `plain_http`, true for a connection that is not `wss` (as uvicorn reports the scheme; CodefyUI never reads `X-Forwarded-Proto`) from a non-loopback peer, and the panel shows a "Plain HTTP" badge for it. The Add worker dialog shows, for an `https` address, the `openssl` command that computes the fingerprint on the proxy host, or the fingerprint itself (pinned in the generated command) when the new `CODEFYUI_TLS_CERT_FILE` names a certificate the server can read (read again only when the file changes); for a plain `http` address to another machine it shows a warning. The dialog now shows the command the server builds: `POST /api/workers/enrollments` takes an optional `control_url`, and the new `POST /api/workers/agent-command` rebuilds the command when the address field changes. `GET /api/workers/enrollments` adds `tls_fingerprint` and `fingerprint_command`. `trustme` joins the `[dev]` extra for the tests. English and zh-TW. Nothing changes for a same-host agent or one dialling a loopback address.
- **A worker must run the same CodefyUI version as the server, and one whose node types differ is marked degraded** ([#781]). The worker handshake is checked in the new `core/worker_handshake.py`: an agent of another version is refused with both versions in the reason (`version mismatch: worker 3.1.0, control plane 3.1.2`), read off the raw `hello` so even a message this build cannot parse gets it, and the Workers panel lists each refused name with its last reason and address (kept in memory, cleared when the name connects) under Refused connections; an attempt to take a connected worker's name is listed there, never on that worker's card. When the agent starts, a short-lived helper subprocess (the agent itself stays torch-free; a stop meanwhile ends it at once) discovers the nodes and reports the environment fingerprint and the node catalog: the sha256 of every node type with its definition as `GET /api/nodes` serves it, param options as declared so hardware does not change it (`node_registry.node_catalog`). A catalog that differs from the server's makes the worker `degraded`, and its card lists the types it lacks and the ones only it has. `target: any` skips a worker that lacks types or reported no catalog (one with only extra types stays eligible). The node types a worker run uses (after preset and subgraph expansion, plus the nodes of every installed preset a Map runs) are computed once at submit; a run naming a worker whose catalog differs is refused with `400` naming the missing types, and every worker run is checked again before `assign`. The worker's fingerprint is stored on its `workers` row (migration 011; a reconnect without one clears it) and in `exec_run_fingerprints`, and each run it executes records it as the run's `fingerprint_digest`, so the Runs panel names the worker's environment. `GET /api/workers` gains `node_catalog`, `degraded_reasons` and `rejections`. Frames now ignore fields they do not know, and `hello` / `welcome` carry `capabilities` (`ack`, `mounts`): from protocol version 3 on, an additive feature declares a capability instead of bumping the version. Nothing changes without a worker.
- **The control plane can start a worker on `user@host` itself, connected back through `ssh -R`** ([#784]). For a GPU server reachable only over SSH: the Workers panel's Add worker dialog gains **Over SSH** (target, port, identity file, remote `cdui` path, worker name), and the server keeps one managed `ssh -T -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -R 127.0.0.1:<remote port>:127.0.0.1:<port>` process per entry (`core/ssh_launch.py`, new `ssh_workers` table, migration 012), restarted with backoff (2 s doubling to 60 s), relaunched at startup, and shown on the worker's card as Connecting / Up / Failed (with the last lines ssh or the agent wrote) / Stopped. The system `ssh` and the server account's ssh config are used, so `Host` aliases and `ProxyJump` work; `StrictHostKeyChecking=accept-new` by default (`CODEFYUI_SSH_STRICT_HOST_KEY_CHECKING=yes` to require a known host); the remote port comes from `CODEFYUI_SSH_REMOTE_PORT_RANGE` (`18000-18100`) and moves on a forward failure. Each start sends a one-time, 10-minute enrollment token (bound to the worker once it is enrolled) on ssh's stdin, never on a command line; the agent stores its worker token on the remote host and reuses it. The remote command calls the launcher by path (default `~/CodefyUI/cdui`) with `~/.local/bin` on PATH, and a dropped session (a laptop asleep) leaves the remote agent and its runs going for `CODEFYUI_WORKER_RESUME_GRACE_S`: the next launch re-creates the tunnel on the same remote port, the remote script re-attaches to the surviving agent instead of starting a second one (ending a stale sshd that still holds the port first), and the runs resume per #783. Disable drains the worker, then stops the remote agent through the session (a short separate ssh when none is up) and ends it. A tunnel `Host` (`127.0.0.1:<remote port>`) reaches `/ws/worker` and `POST /api/workers/enroll` only. New routes: `GET/POST /api/workers/ssh`, `POST /api/workers/ssh/{id}/enable|disable`, `DELETE /api/workers/ssh/{id}`; `DELETE /api/workers/{id}` also deletes the worker's SSH entry. A remote sshd that forbids forwarding is a final Failed state with its reason (Retry restarts it), not a port walk; the first start on a new port runs `cdui agent forget` first, and a credential this server refuses on a tunnel, or one the agent says is for another worker, restarts it the same way; enrollment through a tunnel is rate-limited per tunnel; add, enable, disable and delete of one entry are serialised; a disabled row keeps its worker drained when it connects; the panel shows the remote agent pid. Nothing starts until an SSH worker is added.
- **Runs that read uploads or write files can go to a worker with no shared filesystem: the transfer storage backend** ([#785]). When the run's files are all uploads picked in a file field (CSVReader, ImageReader, ModelLoader, CheckpointLoader ...) and add up to at most `CODEFYUI_TRANSFER_MAX_INPUT_BYTES` (2 GiB), a worker without the `data` mount takes it; a worker with the mount is still preferred (`any` tries those first). The assignment names each input by SHA-256 (kept in a new `file_hashes` table, migration 013, recomputed when a file's size or mtime changes); the agent fetches what its `<user-data>/agent-cache/<sha256>` lacks from the existing download routes with its worker token (and its TLS verification), checks the hash, and gives the run a data folder of its own under `agent-runs/<run id>/data` with copies of the inputs, reporting `run_warning` frames of kind `transfer_progress` ("fetching inputs 1/3: train.csv (1.2 MiB, fetched)"). From a thread of its own, before `run_finished`, it uploads to the new streamed `POST /api/runs/{id}/artifacts/upload` (worker token, only for a run on that worker, capped by `CODEFYUI_MAX_UPLOAD_SIZE`): every artifact file into `<data folder>/runs/<run id>/`, which retention and **Delete** remove with the run; every other file the run wrote under `models/`, `media/` or `output/` into this server's own data folders at the same relative path, as on a local run (kept; a different file there is never overwritten, the newer one is suffixed); and last the interrupt checkpoint. Rows are listed with `backend: "transfer"` and downloadable from `GET /api/runs/{id}/artifacts/{artifact_id}/download` and the Runs panel's **Download**. A run the backend cannot serve (a plain path, an upload this server lacks, inputs over the cap, or `CODEFYUI_TRANSFER_ENABLED=0`) keeps #782's refusal, now with the reason. The agent and the control plane each declare a `transfer` capability (#781's rule); a run goes through the transfer backend only to a worker that lists it. Through an SSH worker's tunnel (#784) the input downloads and the upload route are reachable with a valid worker token only (`403` without; every other path stays `421`).

### Changed

- **`cdui start` names the worker agent when it refuses `--workers` or ignores `WEB_CONCURRENCY`** ([#778]). The message said "CodefyUI serves from a single process", which read as if no run could execute outside that process. It now says that the server runs as a single process and that `cdui agent start` gives runs processes of their own, in English and zh-TW. The refusal itself is unchanged: `--workers` after `--` still exits with code 2, and `WEB_CONCURRENCY` is still dropped.

### Fixed

- **An SSH worker's tunnel no longer hands the session token to other users of the GPU host** ([#784]). The `ssh -R` forward listened on a TCP port of the remote host's loopback and landed on the control plane's own port, where a `Host` header naming the tunnel marked a request as tunnelled; any other user of that host could connect to the port and ask `GET /api/auth/bootstrap` with `Host: 127.0.0.1`, and get the session token, or bind the port first while the tunnel was down and catch the agent's worker token. Now the remote end is a Unix socket in `~/.codefyui-ssh/<id>-<slot>/` (mode `0700`, created by a short ssh before each session; OpenSSH 6.7 or later), where `<id>` is the control plane's instance id kept in its user-data directory (`ssh-instance-id`), so two control planes on one remote account never share a directory, socket, credential or agent. The agent dials it with the new `cdui agent start --uds PATH` (no proxy from the environment applies) and stores its credential under `http://cp-<id>.invalid:<slot>`. The forward lands on a listener the control plane opens per SSH worker (`core/tunnel_listener.py`): a Unix socket in a private temporary directory (an ephemeral `127.0.0.1` port on Windows) that serves only `/ws/worker` (worker token; never the session token), `POST /api/workers/enroll`, the transfer backend's input downloads and `POST /api/runs/{id}/artifacts/upload` (worker token), and answers `404` to everything else. No `Host` header counts as tunnel traffic any more, so the plain-HTTP badge and the per-tunnel enrollment rate limit no longer trust it either, and a token refused on the listener no longer makes the control plane wipe the agent's credential: only the agent's own report of a refusal does. Disable and Remove now give the agent 60 s (was 10 s, the agent's own run grace) to stop its runs, upload their last files and report them before ssh is ended, and a run still unreported then ends `interrupted` at once instead of after the 5-minute resume grace. A server shutdown stops the SSH workers while the local runs drain (25 s in all for the SSH workers), so the local drain never waits behind them; under `cdui stop`'s 2 s kill the SSH runs' last reports are best effort and the next start marks them `interrupted`. A refused worker token is answered HTTP 401 (other handshake refusals stay 403), and only that makes an SSH worker forget its credential; a re-attached session reads only the agent's new output. An agent of an earlier build left in the old `~/.codefyui-ssh/<slot>/` layout, dialling TCP, is stopped once no session is attached to it. A one-shot ssh (stop, prepare) that times out or is cancelled is killed and reaped instead of left running, and a remote home directory whose path ssh cannot forward (a space or `:`) is refused with that reason. `CODEFYUI_SSH_REMOTE_PORT_RANGE` now numbers slots, not remote ports.
- **Deleting an SSH worker cleans up after it on the remote host, and its remote script leaves no `tail` behind** ([#829]). Delete (and Remove) stopped the remote agent but left `~/.codefyui-ssh/<id>-<slot>/` and the credential the agent had stored for that slot, one of each per deleted worker. Once the session has ended, Delete now answers and runs one more short ssh in the background that forgets that credential (`cdui agent forget`) and removes this control plane's slot directory, never another's; the slot stays reserved until then, an unreachable host is logged with what was left, and a server shutdown cancels the clean-up cleanly. Disable keeps both, since Enable reuses the credential. Delete also revokes the worker on the control plane, as Remove does, so the same name can be added again. The remote script could also die before it ended its `tail -f` of the agent's log: after a dropped session its stderr is a broken pipe, and a shell that reports a job it killed (bash does; dash does not) was killed by SIGPIPE writing that. It now writes nothing once its output is in place, ends its `tail` from an exit trap on any signal, and ends its grace timer's `sleep` with the timer. The Disable paragraph of the remote workers guide also said a run still on the worker ends `interrupted`; a run that stops within its 10 second grace ends `cancelled`.
- **`cdui` no longer reinstalls uv in an endless loop when `~/.local/bin` is not on PATH** ([#809]). A non-interactive shell such as `ssh host 'cdui ...'` reads no rc file, so the uv the astral installer put in `~/.local/bin` stayed invisible: `cdui` downloaded it again, relaunched itself with the same PATH, and repeated until killed. `cdui` (the Python side and both launchers) now looks for uv in the installer's directories (`$UV_INSTALL_DIR`, `$XDG_BIN_HOME`, `~/.local/bin`, `~/.cargo/bin`; `%USERPROFILE%\.local\bin` and `%USERPROFILE%\.cargo\bin` on Windows) and puts the one it finds first on PATH before downloading anything. After an install it does the same before relaunching, and a relaunch that still finds no uv prints the usual install-failed advice and exits 1 instead of downloading again.
- **A node `device` set to a specific card (`cuda:1`, `mps:0`) now runs and exports** ([#802]). On a machine with more than one CUDA card the node config panel offers `cuda:0`, `cuda:1`, ... for every node-level `device` param, but graph validation compared the value with the param's static options (`auto`, `cpu`, `cuda`, `mps`) and refused the run or the Python export with "value 'cuda:1' is not one of its options". Validation now also accepts `cuda:N` and `mps:N` on those params; any other value is refused with the same message as before, and the generated script of a graph that already validated is unchanged.
- **The Weight-Decay-Regression and LSTM-Forecast-Sine paper examples run on a GPU** ([#808]). Their chart scripts built a `torch.linspace` grid and a `torch.arange` of step numbers on the CPU and stacked them with the model's predictions, which a CUDA or MPS run puts on the GPU, so the run failed at the chart with "Expected all tensors to be on the same device". Both scripts now pass `device=device`, the PythonScript global that names the run's device. No other example script that reads its inputs builds a tensor from a shape or a range.
- **Normalize applies wired `stats` on a GPU run** ([#808]). The stats travel as lists, and turning them back into tensors put them on the CPU while the tensor being normalised was on the run's device, so Iris-Sklearn-KNN and Tabular-Iris-Pipeline failed on CUDA with "Expected all tensors to be on the same device, but found at least two devices". They are now made on the tensor's device.
- **BradleyTerryTrain fits its reward model on a GPU run** ([#808]). It built the reward head on the CPU and fed it the preference pairs, which a CUDA run puts on the GPU, so Reward-Hacking-Shortcut failed at the first forward pass. The head is now moved to the pairs' device after its seeded initialisation, so the curves are the same numbers on either device.
- **A worker frees a run's device only after the run's subprocess has exited** ([#764]). The agent reported `run_finished` as soon as the subprocess said how the run ended and only then waited for the process, so the server could start the next run on that card while the previous run's CUDA context still held its memory; a subprocess that lingered with its pipe open also kept the report waiting indefinitely. The agent now keeps reading (and dropping) the subprocess's output until it exits, waits for the exit (up to 10 s, then `terminate()`, then `kill()` 5 s later) and sends `run_finished` afterwards, with the same content as before. A cancel that arrives in that window stops the process at once.
- **Cancelling the run at the front of a queue starts the run behind it** ([#764]). Only a cancelled device-set run that held a reservation moved its queue on, so cancelling an `any` run waiting for a worker, or a run the scheduler failed to place, left the next run waiting until something else freed a slot. Cancelling the front run now offers the next one to the scheduler right after the cancel. Cancelling a sweep or a study offers the queues once, after every child is cancelled, so no queued sibling starts only to be cancelled a moment later.
- **An `any` run with a CUDA set that a worker renumbers runs on a worker only** ([#764]). The server could take such a run itself when it had every card of the set, but it does not renumber the set from `cuda:0` the way a worker's subprocess does (`CUDA_VISIBLE_DEVICES`), so a node pinned to `cuda:1` addressed a different card than on a worker. A set of more than one CUDA card, or of one card other than `cuda:0`, now waits for a worker that offers the whole set, and the submit is refused with `400` when no worker the server has seen offers it. `cpu`, `mps` and `["cuda:0"]` sets, `any` without a set, and `local` with one are unchanged.
- **Queues that share one device take turns** ([#764]). A finished run's own queue was always offered the freed slot first, so a long line in `cuda:0` could keep `any/cuda` or a same-host worker's `<worker>/cuda:0`, which take the same card, waiting indefinitely. A freed slot now goes to the oldest waiting run at the front of any queue, by submit order. A worker heartbeat that adds, removes or replaces a device now also offers waiting runs to the scheduler; changed memory figures alone do not.
- **Removing a worker ends the runs waiting for it to reconnect** ([#764]). Remove (and Delete on an SSH worker) ended a worker's runs only when it was connected; a run already `disconnected` stayed that way forever with its slots held, since the watchdog only expires runs of workers still in the list, and a Stop on it retried every 0.2 s for a worker that no longer existed. Removing a worker now ends every run on it `interrupted` at once, and a Stop for a run whose worker is gone ends it.
- **A worker run that ends during a connection drop keeps its files** ([#764]). With no shared folder the agent gave up on an upload after three quick attempts, so a run that ended while the control plane was unreachable reported `succeeded` with its checkpoints left on the worker (where run retention later deleted them). An upload that fails because the control plane is away (no connection, or 408, 429, 502, 503, 504) is now retried, waiting longer each time, for as long as the control plane keeps a disconnected worker's runs (`CODEFYUI_WORKER_RESUME_GRACE_S`, which `welcome` now carries as the optional `resume_grace_s`; 5 minutes against an older control plane). A run's files share one window, so once it has run out each remaining file is tried once; another 5xx still fails after three quick attempts. The run's end is still reported after its uploads.
- **A queued `any` run that can use the transfer backend no longer gives a reason naming no worker** ([#764]). While it waited for a busy slot it read "waiting for a worker that offers cuda: are skipped by `any`".
- **Uploads interrupted by a server stop no longer leave `.incoming-*` files behind** ([#764]). Each upload in progress is recorded in `<data root>/.upload-ledger/`; startup removes the temporary files the ledger still names (no scan of the data folders), and the models and media listings never show one.
- **`cdui agent start --devices` accepts `mps:0`** ([#764]). The flag compared the names as typed with the probe's, so `mps:0` (the name runs use) and `cuda:01` were refused as not found; it now reads devices in the protocol's spelling and refuses an unknown name, or a bare `cuda` that names no card, with the accepted forms.
- **A transfer worker's input cache no longer serves a file edited right after it was fetched** ([#764]). The cache in `<user-data>/agent-cache/` trusted an entry whose size and mtime matched the ones recorded when it was verified; on Windows (and other coarse file clocks) an edit of the same size within one clock tick of the fetch kept both, so the edited file was used as the input it no longer was. An entry verified within 3 s of its last change (its mtime, or off Windows its ctime when later) is now hashed again on its next lookup, and the stamp also records the file id and, off Windows, the ctime.
- **`cdui agent start` messages such as "Enrolled; the worker credential is stored in ..." reach a supervisor's log** ([#764]). They went to stdout without a flush, so under a pipe they sat in the buffer and were lost when the agent was killed (always the case for a stop on Windows); every message is now flushed as it is printed.
- **SSH workers on Linux and BusyBox hosts find their running agent again** ([#764]). The remote scripts searched `/proc/<pid>/cmdline` as it is, with its arguments separated by NUL bytes, so a check spanning two arguments never matched on Linux: an agent of an earlier build (the old `~/.codefyui-ssh/<slot>/` layout, dialling TCP) was neither stopped nor reported before a session. The arguments are now joined with spaces first. Under BusyBox `sh` (Alpine and other minimal images) the `ps` applet has no `-p`, so every agent looked dead: a new session never re-attached and started a second agent next to the first. Liveness is now read from `/proc/<pid>/status` where there is one, `ps -p` elsewhere.

### Internal

- **The SSH script tests no longer kill pytest on Ubuntu** ([#764]). They cleaned up with `kill -9 -<pgid>`, which procps-ng's `kill` (Ubuntu 22.04) runs as `kill(0, SIGKILL)`, taking pytest's own process group with it; the Linux CI jobs hung until their timeout. They signal through `os.kill` / `os.killpg` now, and reading a remote script's output gives up after 30 s instead of waiting forever.
- **The run service hands a run to an executor instead of calling the engine itself** ([#766]). `RunService._execute` now builds one `ExecutionRequest` and awaits `Executor.run`, which returns an `ExecutionOutcome(status, error)`; the default `InProcessExecutor` (`backend/app/core/executors.py`) is the old `_execute` body, so runs execute exactly as before. The event payloads the three engine bridges built are now pure functions in `backend/app/core/run_events.py`, and persistence goes through `RunSinks` back into the service, so a worker subprocess can later produce the same payloads. No event payload, event order or option changes; an executor that raises or reports an unknown status files the run as failed instead of leaving it unfinished. The unused `run_service.apply_seed` alias is removed.
- **A `single-node-parity` CI check runs exported examples and pins the default submit path** ([#765]). Every CPU example the smoke suite executes is now exported, run under `python -I` in an empty folder the way a course grader runs it, and compared with the same graph run in-process: the order its nodes run in, and its printed output or GraphOutput JSON. Three graphs submitted over `POST /api/runs` with default settings have their event sequence compared with `backend/tests/snapshots/single_node_parity.json`, which changes only in a commit that means to change it. Both modules also run in the full suite.
- **The run queue asks a scheduler which slots a waiting run may take** ([#768]). `RunService._pump` now hands the front of each device FIFO to a `Scheduler` (`backend/app/core/scheduling.py`), which answers with a `Placement` (worker, devices, slots) or `None` to keep the run waiting. Slots are counted per `(worker_id, device)` pair, and a run gives back every slot of its placement when it ends, after which every waiting queue is offered to the scheduler again (also available as `RunService.reschedule()`). A scheduler that raises, or returns a placement with no slots, leaves the run queued. The default `LocalScheduler` applies the same per-device caps to the `local` worker, so queue order, caps, `queue_position` and `exec_runs.queue_key` are unchanged.
- **A test reads every example's PythonScript code for tensors made off the run's device, and `scripts/device_smoke.py` runs the graph on the device it names** ([#808]). `test_example_script_devices.py` fails when a script that reads `inputs` calls a shape or range factory (`torch.linspace`, `torch.zeros`, ...) without `device=`, the #808 bug, which a CPU-only CI cannot reach by running the graph. `device_smoke.py` now sets the run's device (`ExecutionContext.device`, as `cdui run --device` does) as well as each node's `device` param; before, nodes left on `auto` such as Inference ran on the CPU and the two #808 examples passed it on a GPU machine. It also adds those two examples to its default list, resolves graph paths from the directory it was started in (it changes to `backend/` first, so a relative path was reported `[SKIP]` and the run still said all passed), and counts a missing graph as a failure.

## [3.0.2] — 2026-10-14

Fixes the package upgrade 3.0.1 introduced for `cdui plugin sync`: an
install that upgrades packages now resolves them together with everything
already installed, so it cannot leave an installed package outside the
versions it requires.

### Fixed

- **A plugin install that upgrades packages no longer breaks the ones it leaves in place** ([#762]). In 3.0.1, `cdui plugin sync` with no server running asked uv for the plugin's packages alone, and uv does not check the packages it does not touch: installing the `eval` pack upgraded `huggingface-hub` to 2.2.0 under a `datasets` that requires `<2.0`. The install now resolves the plugin's packages together with every installed package, keeping installed versions wherever they fit (`huggingface-hub` 1.33.0 in that case), and still pins the PyTorch build and packages installed from a URL or a path. To repair an install that 3.0.1 already changed, run `uv pip check` in the backend venv and reinstall what it names with the server stopped, for example `uv pip install --python backend/.venv/bin/python "huggingface-hub<2"`.

## [3.0.1] — 2026-10-14

A fix for installing plugin packs from the terminal: `cdui plugin sync` with
the server stopped can now upgrade the packages a pack needs, which is what
the built-in `eval` pack needs on an install updated from an earlier release.

### Fixed

- **`cdui plugin sync` installs a pack whose packages need an upgrade when no server is running** ([#760]). The CLI installed a plugin's Python packages add-only even with the server stopped, so on an install with `safetensors` 0.7.0 the built-in `eval` pack failed with "cannot be installed while the server is running", and stopping the server changed nothing. `cdui plugin install`, `sync`, `update` and `link` now hold the server's instance locks during the install; when no server is running, a conflicting add-only install is retried with only the PyTorch build pinned (`torch`, `torchvision`, `torchaudio` and packages with a local build tag such as `+cu128`). Beside a running server the install stays add-only and exits `3` with the command to run, as before.

## [3.0.0] — 2026-10-14

3.0.0 is the baseline later releases stay compatible with, starting with the
Export Python script's contract with course graders (#558): the shape of each
node function, one sorted JSON line on stdout, exit codes 0/1/2, and data files
found in the working directory. The code is the same as 3.0.0rc2, which testers
checked before this release.

Compared with 2.10.0, the only change is the removal of the compatibility paths
that 2.0 kept for one release.

### Removed

- **Compatibility with pre-#117 log formats and the pre-v2 `stop` action** ([#757]). The Results panel no longer parses `__PROGRESS__:` / `__IMAGE__:` prefixed log messages, the canvas reads a node's progress, text, images and tensor summary only from the `outputs` list of a `node_status` frame, and the execution WebSocket answers `stop` with `Unknown action: stop` instead of treating it as `cancel`. Only a mix of versions from before 2.0 is affected; every in-tree client already sends the structured forms.

## [3.0.0rc2] — 2026-10-14

The second release candidate for 3.0.0. It removes the compatibility paths
that 2.0 kept for one release: pre-#117 log formats and the pre-v2 `stop`
WebSocket action. Nothing else changed since 3.0.0rc1.

Install it with `CODEFYUI_RELEASE_TAG=3.0.0rc2`.

### Removed

- **Compatibility with pre-#117 log formats and the pre-v2 `stop` action** ([#757]). The Results panel no longer parses `__PROGRESS__:` / `__IMAGE__:` prefixed log messages, the canvas reads a node's progress, text, images and tensor summary only from the `outputs` list of a `node_status` frame, and the execution WebSocket answers `stop` with `Unknown action: stop` instead of treating it as `cancel`. Only a mix of versions from before 2.0 is affected; every in-tree client already sends the structured forms.

## [3.0.0rc1] — 2026-10-14

The release candidate for 3.0.0. It carries the same code as 2.10.0 under the
new version number, so that it can be installed and tested before 3.0.0 is
published. 3.0.0 is the baseline later releases stay compatible with, starting
with the Export Python script's contract with course graders (#558): the shape
of each node function, one sorted JSON line on stdout, exit codes 0/1/2, and
data files found in the working directory.

Install it with `CODEFYUI_RELEASE_TAG=3.0.0rc1`. A pre-release is never marked
Latest, so the installers and `cdui update` stay on 2.10.0 without that
variable.

## [2.10.0] — 2026-10-13

This release follows a correctness audit of every built-in and pack node
against torch, numpy and scikit-learn references, and fixes the wrong numbers
it found: binary accuracy, multi-output R², class indices across dataset
splits, per-row Normalize statistics, in-place script edits, nodes that reseeded
the global RNG, and more. It adds a Paper Reproductions gallery section with 17
examples that each reproduce one published method's central claim in seconds on
a CPU, and an RLTrainingLoop node that trains REINFORCE, DQN and PPO agents on
the canvas.

The 2026-10-13 issue batch rounds it off: ReduceLROnPlateau gets a `mode`
param, KFoldSplit makes k-fold cross-validation a sweep, every run records the
environment that executed it, a picture drawn inside a block reaches the
Execution Log and the Inspector, an `eval` plugin pack evaluates Hugging Face
checkpoints with item-aligned A/B diffs, and studies run on the server and
survive the browser and a restart.

### Added

- **Paper Reproductions, a new gallery section with 17 examples** ([#739], [#742], [#743], [#744]). Each graph reproduces one published method's central claim with built-in nodes, trains end to end on a CPU in seconds, and quotes the paper, the recipe and the measured numbers in a bilingual note, with a README beside the graph. Classics of optimisation and regularisation on MNIST subsets: dropout (Srivastava 2014), batch normalisation at a high learning rate (Ioffe & Szegedy 2015), skip connections against the degradation of a 20-layer plain net (He 2016), Adam against SGD and momentum (Kingma & Ba 2015), label smoothing and its effect on confidence (Szegedy 2016, Müller 2019), cosine annealing with warm restarts (Loshchilov & Hutter 2017), vanishing sigmoid gradients (Glorot & Bengio 2010). Sequences and regression: gradient clipping for an exploding RNN (Pascanu 2013), a 2-D autoencoder of MNIST against PCA (Hinton & Salakhutdinov 2006), an LSTM forecasting a noisy wave (Hochreiter & Schmidhuber 1997), a transformer that learns to sort (Vaswani 2017), weight decay against fitting noise (Krogh & Hertz 1992), early stopping on validation loss (Prechelt 1998). Reinforcement learning: REINFORCE (Williams 1992), DQN (Mnih 2013, 2015) and PPO (Schulman 2017) each solving CartPole-v1, and Q-learning crossing a trap grid (Watkins 1989). The section renders between Training and LLM as "Paper Reproductions" / "論文復現"; the `papers` key is the sixth value `gallery.section` accepts.
- **RLTrainingLoop trains an agent on the canvas** ([#741]). The new RL node runs the collect-and-update loop for REINFORCE, DQN (replay buffer, target network, double DQN) and PPO (GAE, clipped objective, entropy bonus) over an `EnvWrapper` Gymnasium env or the built-in `GridWorldEnv`, with the network from the DQN, PPO or SequentialModel nodes and an Optimizer. Params show only for the selected algorithm; `target_return` stops the run once the mean of the last 20 episode returns reaches it; the Training tab shows the live curve; every random draw comes from one local generator seeded by `seed`, so a seed reproduces a run; `mean_return` and `solved_at_episode` are recorded as run metrics for sweeps. With seed 0 on a CPU, REINFORCE solves CartPole-v1 at episode 280 in 2 s, PPO at 532 in 8 s and DQN at 514 in 27 s.
- **TrainingLoop reports the epochs it ran, and CheckpointSaver can take its epoch from it** ([#740]). A new `epoch` output carries the number of complete epochs (fewer than `epochs` after an early stop or `max_steps`), and CheckpointSaver's optional `epoch` input replaces the typed param when wired, so a resume continues where the run stopped.
- **Token targets, a gradient-norm port, multi-series line plots and episode labels for RL runs** ([#745]). `TensorDataset` gains a `token` target type that keeps `[N, T]` integer token ids as int64, so a dataset built from tensors trains with LMCrossEntropyLoss; TrainingLoop gains a `grad_norms` output holding the pre-clip gradient norm of every optimizer step when `log_grad_norm` is on, so a graph can plot or print it; `Visualize` draws a `[K, N]` tensor (K up to 12) as K series with a legend instead of one flattened curve; the Training tab labels an `RLTrainingLoop` run as episodes and shows the episode return and the mean return; and a OneCycleLR whose `total_steps` is below the planned optimizer steps stops the run before the first epoch with an error naming both numbers, where torch used to fail mid-run.
- **`LRScheduler`'s ReduceLROnPlateau gets a `mode` param, and TrainingLoop feeds a `max`-mode schedule `val_accuracy`** ([#747], completing [#700]). `mode` (min or max, default min, shown only for ReduceLROnPlateau) reaches torch, so a schedule can follow a rising accuracy; `patience`, `threshold`, `min_lr`, `milestones`, `eta_min`, `T_mult` and `pct_start` had already landed. TrainingLoop used to step every plateau schedule with the loss, so a max-mode schedule would have cut the learning rate while the model was still improving; it now steps a max-mode schedule with that epoch's `val_accuracy`, and stops before the first batch, with a message naming the fix, when no `val_dataloader` is wired or the loss is not a classification loss. Saved graphs default to `min` and keep their learning-rate sequence, Export Python carries the param, and every per-type param is tested against a hand-built torch scheduler.
- **`KFoldSplit` holds out one fold of a k-fold split, so a sweep over its `fold` param is k-fold cross-validation** ([#748], closing [#712]). It takes TrainTestSplit's `features` and `labels` and returns `x_train`/`y_train` and `x_val`/`y_val` exactly as sklearn's `KFold` cuts them, or `StratifiedKFold` with `stratify` on. The folds depend only on `n_folds`, `shuffle` and `seed`, never on the run seed, so every variant of a sweep over `fold` from 0 to `n_folds - 1` holds out a different fold of the same partition, and the mean of the recorded metric across the variants (RegressionMetrics' `r2`, Accuracy's `accuracy`) is the cross-validation score.
- **Each run records the environment that executed it** ([#749], part of [#344]). `GET /api/system/fingerprint` returns a versioned description of the server (CodefyUI version and checkout commit, Python, torch/torchvision/numpy, CUDA/ROCm/MPS facts, offered devices, enabled packs with their revisions, custom-node hashes, Package Center versions and the numerics environment variables; no host name, user name or home path) and a sha256 digest of its canonical JSON. When a run starts executing, not when it is submitted, the server stores that document once by digest and records `fingerprint_digest` and `execution_facts` (the requested device, seed and determinism next to the resolved ones and torch's numerics switches) on the run, so a queued run that waited through a server update names the environment that actually ran it. `GET /api/system/fingerprints/{digest}` resolves a digest after its runs are deleted, and the Runs panel detail shows the first twelve characters of the digest with the full digest on hover.
- **An `eval` plugin pack turns a model evaluation into a graph whose numbers trace back to the exact weights, tokenizer, settings and file that produced them** ([#752], part of [#139]). Eval-JSONLDataset and Eval-PromptTemplate build an eval set with stable ids and a content hash; Eval-HFModelLoader and Eval-HFProcessorLoader resolve a revision to one commit before loading, respect `HF_HUB_OFFLINE` and download into CodefyUI's own cache; Eval-BatchInference writes a prediction table with a status per item, keeps the finished items when a run is stopped and isolates a failing item instead of losing its batch; Eval-ExactMatch, Eval-F1Score and Eval-TopKAccuracy match scikit-learn and are logged as run metrics; Eval-CompareRuns aligns two runs by id, refuses duplicate or mismatched item sets and feeds Stats-ChartView and Stats-TableView. The pack ships an A/B example over two tiny sentiment checkpoints, and installing it brings `transformers`.
- **Studies run on the server and survive the browser and a restart** ([#753], part of [#343]). `POST /api/studies` takes N variants (a whole graph, or param `ops` on a base graph), R repetitions and an exact objective (`node_id`, `metric`, `direction`). The server schedules every (variant, repetition) as a queued child run with seed `(seed + r) mod 2^32`, records each attempt and its evidence (objective value, final metrics, timestamps, environment digest) so the result outlives run retention, and keeps an audit log with cursor replay under `GET /api/studies/{id}/events`. An `Idempotency-Key` makes a retried submit return the same study, and reusing the key for another request is a 409. Cancel keeps completed repetitions; after a restart a study is `interrupted` until `POST /api/studies/{id}/resume`, which re-runs only cancelled, interrupted or lost repetitions as new attempts with the same seed (`resume_policy: "auto"` resumes on its own). Rankings include only variants whose repetitions all succeeded and recorded the objective, exact ties share a rank, and the budget fields `max_runs` and `max_parallel_runs` are enforced.

### Fixed

- **Step-milestone checkpoints store the epochs completed** ([#740]). `checkpoint_every_steps` stored the optimizer-step count as the checkpoint's epoch and named the file `-e{step}`, so a step-5 checkpoint from inside epoch 2 loaded as epoch 5 and the resume trained nothing, and a step-4 file could overwrite the epoch-4 file. The file is now `-s{step}.pt`, the epoch field holds complete epochs, and the step goes in the artifact metadata.
- **`Loss(CrossEntropyLoss)` on `[B, T, V]` logits averages over every token** ([#740]). With `[B, T]` integer targets whose shape equals the output's first two dimensions, the logits are reordered to torch's `[B, V, T]` layout, so the plain Loss node gives the same number as LMCrossEntropyLoss; T == V used to give a silently wrong loss and T != V a torch error. `val_accuracy` on such models is token accuracy and skips the loss's `ignore_index`. Conv1d `[B, C, L]` outputs keep their layout.
- **Optimizer flags read "false" as false and `lr` as a number** ([#740]). `amsgrad` and `nesterov` were read with `bool()`, so the string "false" turned them on, and a learning rate typed as text raised a torch TypeError.
- **Smaller training-loop fixes** ([#740]). NLLLoss on raw logits is refused on the first batch instead of training on a negative loss; integer targets with BCEWithLogitsLoss or MSELoss are cast to float; `reduction=none` gives an error naming the param instead of an autograd failure; `val_every_steps` no longer advances the training RNG (trained weights used to differ by up to 0.079 with it on); `val_accuracy` is recorded for a single-logit BCEWithLogits model, so `monitor=val_accuracy` works there; a model that returns a tuple or dict gets an error saying what it returned; the `losses` and `val_losses` ports say they hold the mean of per-batch losses.
- **EvaluateModel scores binary classifiers correctly** ([#733]). A model with a single output (`[B, 1]` or `[B]`, as trained with BCEWithLogitsLoss) is scored as binary at logit 0, and `[N, 1]` labels are read as `[N]`. Before, argmax over one column predicted class 0 for every row and `[N, 1]` labels broadcast, so a 0.99-accurate model reported an accuracy of 101.0. Labels that still do not fit the predictions raise an error naming both shapes. TrainingLoop's val_accuracy uses the same rule, and EvaluateModel moves batches to the device the way TrainingLoop does, so float64 datasets evaluate on MPS.
- **RegressionMetrics averages R² over outputs** ([#733]). With `[N, T]` predictions and targets, R² is computed per column and averaged, as sklearn's `r2_score` does. Before, every column was pooled into one total, so two targets on different scales (about 300 and about 3) scored 0.94 with no signal at all; sklearn gives -0.01. Inputs with the same number of values but different shapes are refused.
- **TrainingLoop refuses a broadcast regression loss and records the LR each epoch trained with** ([#733]). An element-wise loss (MSE, L1, SmoothL1, Huber, BCE, BCEWithLogits) whose model output and targets have different shapes, such as `[B, 1]` against `[B]`, stops the run before the first update and says how to fix it; torch used to broadcast the two to `[B, B]` and train toward the wrong solution with only a server-log warning. With `scheduler_step=optimizer_step` the `lr` series and `lr_history` used to show the next epoch's starting LR; they now show the LR the epoch started with.
- **Map always runs its body** ([#733]). Map is no longer served from the cache: editing the preset it runs had no effect on the next run, and metrics logged inside the body were skipped on a cache hit.
- **Reduce averages integer tensors, and classical nodes agree on class order** ([#733]). `mean` over integer tensors returns a float instead of a torch dtype error, and `dim` accepts a number written as text. LogisticRegression, MLPClassifier, SVMClassifier, RandomForestClassifier, DecisionTreeClassifier and KNN list classes, and order their probability columns, numerically whenever every label is a number (text order put 10 before 2). Accuracy treats `True`/`False` as 1/0. LRScheduler's step_size, T_max and total_steps must be at least 1, and MLPClassifier's learning_rate_init must be positive, so a 0 fails validation instead of failing an epoch in.
- **PythonScript refuses an in-place edit of an input tensor** ([#734]). `x += 1` on `inputs['in1']` rewrote the upstream node's output, so every sibling wired to it saw the edit or not depending on thread scheduling. The node now fails with an error that names the port and says to build a new tensor (`x = x + 1`, or `x = x.clone()` first).
- **Conv2dExplicit convolves integer images in float32, and TensorCreate `full` always returns a float tensor** ([#734]). A uint8 image wrapped mod 256 under Sharpen3x3 and an int64 box blur truncated to 0. The canvas saves 2.0 as `2`, so `full` produced int64 and `requires_grad` failed. A Custom `weights` matrix can also be given as JSON or whitespace text.
- **Layer nodes accept float64 input on CPU as they already did on MPS** ([#734]). Linear, Conv, BatchNorm/LayerNorm/GroupNorm/InstanceNorm, LSTM/GRU, MultiHeadAttention and Transformer Encoder/Decoder cast a float input to their weight dtype; integer input gets an error naming the node and port, and Embedding names float indices. Activation `prelu` runs on MPS.
- **BatchNorm2d and BatchNorm1d canvas nodes keep no running statistics** ([#734]). Outputs are unchanged (batch statistics), but the hidden running mean no longer drifts on every run with persistence on, and a one-value-per-channel input gets a clear error.
- **Add and Mean work on integer and bool tensors, and layer params accept numeric strings** ([#734]). Add's default `alpha=1.0` no longer trips torch's integral-alpha check; Mean promotes to float32 and accepts `dim` as an int, `"2,3"`, `"(2, 3)"` or blank for all elements. Conv2d, pools, Dropout, Softmax, Split, Unsqueeze, Concat and LayerNorm share one set of param parsers with node-named errors, and `bias="false"` on Conv2d no longer keeps the bias. TensorStats summarises integer, bool and half-precision tensors in float64; Visualize tiles an `(N, H, W)` batch and, with ScatterPlot2D, accepts bfloat16; MoELayer returns the rank it was given; InstanceNorm2d checks `num_features`; Softmax and MaskedFill say that a fully masked row gives NaN.
- **Importing a canvas workflow into the layer editor translates params that mean something else there, and refuses what it cannot express** ([#732]). An Embedding's "no padding" `padding_idx=-1` zeroed the last vocabulary row, a Reshape kept the batch entry and gave (4,1,784) where the canvas gave (4,784), an Add with `alpha=2` lost its alpha, LayerNorm, AdaptiveAvgPool2d and MultiHeadAttention failed to build, a canvas self-attention arrived with three inputs and failed at Apply, and the canvas Mean came in as the merge Mean. Each is now translated; an Add with alpha other than 1, a cross-attention node, a Reshape without a batch entry and an unparsable LayerNorm shape stop the import with a message naming the node, and the other adjustments show as warnings.
- **Subtract, Concat and Stack in the layer editor take their operands in the order their labelled inputs show** ([#732]). The operand order used to be the order the wires were drawn, which nothing on screen showed, so redrawing one wire flipped the sign of a Subtract (1.1192 became -1.1192) or swapped the halves of a Concat. These merges now have one labelled input per operand (`a`/`b`, `in0`/`in1`/...), and both the model and the exported Python script follow those labels. Models saved before this keep their numbers.
- **A test split's TensorDataset can use the training split's class numbering** ([#736]). Each TensorDataset numbered only the labels it was given, so a test split missing a class gave the other classes different indices than training did, and a correct model scored near 0% with no error. Wire the training node's `classes` output into the new optional `classes` input of the test node; a label the training split never had stops the run.
- **ImageFolderDataset numbers classes over every split folder, and KaggleDataset no longer loads `train/` and `test/` as two classes** ([#736]). A `val` folder missing a class used to shift the indices of every later class. Classes are now the sorted union of the class folders in train/val/valid/validation/test, and the run log names a missing folder. When a Kaggle dataset root holds only split folders, the node stops and asks for `subdir`.
- **Normalize with axis 1 normalises each test row by its own statistics** ([#736]). Wired per-row stats used to apply training row i's mean and std to test row i. Stats fitted on a different axis are refused, an out-of-range axis gives a clear error, and axis-0 results are unchanged.
- **CSVReader no longer uses a saved row index as a feature, and names the number columns it drops** ([#736]). Without `include_columns`, columns with a blank header (`Unnamed: k`) are left out and named in a warning; on a file sorted by class, an index column alone predicted the label. A column with one text cell, such as a UCI-style `?`, used to vanish silently; the warning now names the column, the cell and the row.
- **A Transform on a DatasetSplit output now applies, and RowSelector `names` selects every matching row** ([#736]). The pipeline was installed on the `Subset` wrapper, which never reads it; it now goes on a copy of the wrapped dataset. RowSelector used to return only the first matching row and accepted a label list of the wrong length. ColumnSelector and RowSelector quote an `indices` value that is not a whole number, TrainTestSplit's declared `test_size` bounds match what it accepts, DataLoader reads `shuffle` written as "false" as false, and the RandomRotation `fill`, SyntheticDataset `noise` and DatasetBatch `start_index` descriptions say what they do.
- **ModelLoader refuses a weights file whose tensor names match none of the model's, and says which `load_mode` to use** ([#731]). With `strict=False`, a file whose keys differed only by a prefix such as `net.` loaded 0 of 9 tensors and the run still succeeded, so training started from random weights. The node now stops with an error listing both sides' names and the prefix that explains the difference, and a partial load writes a run-log warning. `full_model` on a state_dict file and `state_dict` on a full-model file each raise an error naming the right mode.
- **ImageWriter accepts uint8 images and Inference casts float64 input on every device** ([#731]). A uint8 tensor crashed ImageWriter and is now read as 0-255; an image in [-1, 1] gets a warning suggesting `(x + 1) / 2`; `.jpeg` and `.tif` names are kept. Inference used to convert float64 only on MPS. ImageBatchReader patterns support `{a,b}` as the description promised, VideoWrite reports the frame rate a GIF actually plays at, FileReader names the line of a ragged CSV, and ImageReader treats a blank `resize` as no resize.
- **The edu Classifier, AdvancedClassifier and TrainAndEvaluate read a label column tensor as one label per row and sort numeric classes by value** ([#735]). An `[N, 1]` label tensor became the strings `'[0.0]'`, so a perfect fit scored Accuracy 0, and integer classes sorted as text. Edu-KNN voted on tensor labels as the strings "tensor(0)".
- **Edu-PolicyGradient computes log-probabilities with log_softmax, and Edu-TokenEmbedding's ordinal mode refuses more unique tokens than `vocab_size`** ([#735]). At low temperature the old clamp pinned log π at -27.63 and gave a zero gradient where the true values are -100 and [[-100, 100]]. Row ids used to wrap around, so two distinct tokens silently shared one vector.
- **Smaller pack fixes** ([#735]). TrainAndEvaluate's model can be drawn by DecisionBoundary after a run on MPS; FilterRows compares float64 and integer tables at full precision; Edu-ColumnStats computes float64 tables in float64 and returns NaN for a one-row sample std; Edu-LinearRegression gives the minimum-norm solution on collinear columns and names `lr` when gradient descent diverges; Edu-FFN no longer advances the global random stream; BOOL params read "false" as false; CrossAttention and ResBlock name batch mismatches; SentenceEmbedding no longer hands out its cached tensor.
- **Stats-GroupByAggregate drops rows whose group key is missing, as pandas does, and Stats-ConfusionMatrix computes `accuracy` over every sample** ([#730]). Each NaN key used to open its own group, and samples whose class was missing from `class_names` dropped out of the accuracy denominator, so a case with 0.5 accuracy reported 1.0. Numeric keys keep distinct labels and sort numerically.
- **Stats charts say what they left out** ([#730]). Bar charts note a NaN drawn as 0 and no longer drop bars for a short `row_labels` list; Stats-Histogram reports values outside a manual range and closes the last bin label; Stats-Correlation leaves ±Inf out pairwise, as pandas does; Stats BOOL params read "false" as false; Stats-TableView rejects `precision` outside 0-12 with an error that names the param.
- **A VLAModel's, DiffusionTrainingLoop's and VLARollout's `seed` now hold when another node runs beside them** ([#737]). These nodes reseeded the process-wide RNG and then drew from it, so two seeded copies on one level of an unseeded run came out different every run. They now draw from a local generator; VLAModel weights are bit-identical to what a seed gave before, VLARollout's seed also fixes the flow head's sampling noise, and VLAActionEval no longer reseeds the global RNG. Train-DDPM-Blobs' loss curve shifts slightly because the draw order changed (first epoch 1.049 -> 0.999, last 0.0509 -> 0.0511), and a float64 dataset now trains on MPS.
- **Lerp interpolates integer tensors instead of returning `tensor_b`** ([#737]). Alpha was cast to `tensor_a`'s dtype, so an int64 input truncated 0.5 to 0. Integer inputs are promoted to float32; float inputs keep their dtype.
- **Tokenizer shows correct tokens and offsets for Chinese and other multi-byte text** ([#737]). tiktoken tokens that hold part of a character showed as U+FFFD and the offsets drifted past the end of the text. Partial bytes show as `<0xE6>`, and offsets point at the right characters.
- **PerplexityEvaluate refuses a dataset in which every label is ignored, and PolicyRollout no longer records a success rate of 0 for Gymnasium envs** ([#737]). A fully masked dataset reported perplexity 1.0 and ranked first in a sweep. Gymnasium envs name no goal, so `success_rate` is now empty and not logged while `mean_return` still is. Retriever keeps a `min_score` outside -1..1 for a dot-product index; KLDivergence `reduction=none` keeps the batch shape; CosineSimilarity no longer fills its top-k with excluded words; Upsample's `bilinear` works on 1-D and 3-D inputs; DQN and PPO sizes, KLDivergence `input_kind`, DiffusionUNet's odd `time_emb_dim`, GaussianNoise's negative `std` and GroupRelativeAdvantage `normalize` ("false" now means False) give errors that name the node and the param.
- **`LinearRegression` takes a split's `y_train` list, so a numeric CSV target reaches it without a `ColumnSelector`** ([#748]). After CSVReader's `target_type: number` landed, the target still arrived as a LIST and validation refused `TrainTestSplit.y_train (LIST) -> LinearRegression.y_train (TENSOR)`. The port now accepts a tensor or a list of numbers, and a string target fails with a message pointing at `target_type = 'number'`.
- **A picture or chart drawn inside a block or preset card reaches the Execution Log and the Inspector** ([#750], closing [#559]). Each inner node's `inner_node_status` event carries its media and port summary under its run id (`blk/plot`), with or without Record node outputs; the log labels the entry `blk › plot`, and an open block shows that copy's picture, values, edge tooltips and visualization cards. A card's final `node_status` carries a summary of its exposed ports, so its output edges show a value, and an interrupted card no longer reports its inner node's ports as its own. Inside an open block the Inspector reads the inner node's real status: a failed inner node says it failed, and a node skipped because a node before it failed says so at once instead of waiting and then reading as expired.

### Changed

- **The gallery's RL examples and the three CartPole reproductions mark `RLTrainingLoop` as a slow node** ([#744]), so the generic example smoke test validates them structurally and their own pinned tests run them.

- **Clearer node text** ([#737]). AttentionMask states it expects a sequence-first tensor; PolicyRollout states where the temperature applies to `logits` and `log_probs`; PPOClipObjective explains how its `clip_fraction` differs from the SB3/TRL definition; GroupRelativeAdvantage says it uses the population std; Upsample says a single image needs a batch axis.

### Internal

- **Frontend tests print no "not wrapped in act(...)" warnings** ([#751], closing [#505]). Test files that reset a store in `afterEach` unmount first, mount-time reads are awaited, and direct store writes are wrapped in `act()`. The 462-warning allowance file is gone, so `pnpm test` fails on any new act() warning; `pnpm test:act-baseline --allow-increase` recreates the file when a reviewer accepts a rise.

## [2.9.1] — 2026-10-12

This release fixes the issues filed from the 2.9.0 dogfood session and adds
what the CF exam problems need. The new TensorStats node shows a tensor's
shape, min, max, mean, sum and std on its ports and in the Execution Log, so
a problem statement can quote the numbers a correct graph produces. An
exported script reads the data files in its own folder before a same-named
file uploaded earlier, so a judge running the script in a testcase folder
scores the testcase's data. A label column picked with ColumnSelector, or
held as floats, now scores in Accuracy instead of reading 0.

Other additions: File menu Open... and Import..., character- and byte-level
tokenizers, the training transform on ImageReader and ImageBatchReader, a
PositionalEncoding layer and causal checkboxes in the layer editor, sweeps
over classical and RL graphs, TensorDataset and RegressionMetrics for
training on a CSV, LRScheduler parameters, more Conv2d options and a
DatasetSplit node. The fixes cover the canvas, validation, the LM stack, RL
seeding and several nodes whose numbers differed from their docs.

### Added

- **`TensorStats`: shape, min, max, mean, sum and std of a tensor.** Each
  statistic has its own port, and a one-block `report` also goes to the
  Execution Log, so the numbers appear on Run with nothing else wired in. The
  tensor passes through unchanged, so the node can sit on any edge. A problem
  statement can quote "TensorStats after MaxPool2d shows mean=0.076823" as the
  check, and the scalar ports let a judge compare a signature without the full
  tensor. `precision` formats only the report; `std` is the population value;
  integer and boolean input is promoted to float32; an empty tensor is refused
  with its shape in the message.
- **File menu: Open... and Import...** ([#689]). **Open...** shows the Graphs
  panel with the saved graphs, opening the sidebar if it is collapsed.
  **Import...** is the Graphs panel's Import button: it takes a graph (.json)
  or a workspace (.cduiworkspace) and reports "Import failed" for a file it
  cannot read.
- **Character- and byte-level tokenizers for the LM stack** ([#692]).
  LMTokenizer gains `byte` (the 256 UTF-8 byte values plus an end-of-text id,
  257 ids) and `char` (one id per distinct character of the text on its new
  `corpus` input, plus end-of-text and unknown-character ids). Both work with
  LMTokenizedDataset, TextGenerate and CausalLMModel, whose `vocab_size` now
  accepts values down to 2 instead of 256, so the classic character-level GPT
  exercise trains with built-in nodes.
- **ImageReader and ImageBatchReader take the training preprocessing**
  ([#702]). Both have an optional `transform` input: wire the chain the
  training dataset uses as its `eval_transform` (for example
  ToTensorTransform -> NormalizeTransform) and new images reach the model
  exactly as the training images did. Before, the readers only scaled to
  [0, 1], and a CIFAR-10 model trained on normalized images misclassified
  most new images. ImageReader also gets `add_batch_dim`, which returns
  `(1, C, H, W)` so a single image goes straight into a BatchNorm model.
- **The layer editor has a PositionalEncoding layer and causal checkboxes**
  ([#688]). PositionalEncoding adds a sinusoidal position code (or a
  trainable table with `learned`) to `(batch, seq, d_model)` input, so
  Transformer layers built in the editor can use token order. The
  TransformerDecoder layer shows its `causal` setting as a checkbox, on by
  default, and the MultiHeadAttention layer gets one, off by default. With
  `causal` on, a later token never changes an earlier position's output.
- **Sweeps can rank classical and RL graphs** ([#711]). Accuracy records the
  run metric `accuracy`, PolicyRollout records `success_rate` and
  `mean_return`, and BradleyTerryTrain records `train_loss`,
  `train_accuracy` and `holdout_accuracy` each epoch. A sweep of the Iris KNN
  example over `n_neighbors` with objective `accuracy` used to finish with no
  metrics and "no variant recorded a metric named 'accuracy'"; it now ranks
  the variants. When two nodes record the same name, such as the two
  BradleyTerryTrain nodes of the Reward-Hacking example, the sweep says so
  and `objective.node_id` picks one.
- **Train a neural network on a CSV** ([#712]). The new TensorDataset node
  pairs a feature tensor with its targets as a dataset for DataLoader and
  TrainingLoop, so CSVReader → TrainTestSplit → TensorDataset → DataLoader →
  TrainingLoop trains an MLP. CSVReader gains `target_type: number`, which
  outputs the target as floats. TensorDataset's `number` targets are float32
  and a 1-D target becomes `[N, 1]`, the shape of a one-output model, so
  MSELoss compares element by element; `class` targets become int64 class
  indices. The new RegressionMetrics node returns MSE, MAE and R² and records
  them as the run metrics `mse`, `mae` and `r2`.
- **LRScheduler exposes the parameters each schedule is usually tuned by**
  ([#700]). ReduceLROnPlateau gains `patience`, `threshold` and `min_lr`;
  MultiStepLR gains `milestones` (comma-separated, such as "30, 80");
  CosineAnnealingLR and CosineAnnealingWarmRestarts gain `eta_min`, and
  WarmRestarts `T_mult`; OneCycleLR gains `pct_start`. Each shows only for
  the schedules that use it. The defaults are the values the node used
  before, so saved graphs keep their LR sequence, and Export Python passes
  the new values through.
- **More CNN layer options, and a DatasetSplit node** ([#703]). Conv2d, in
  the layer editor and on the canvas, takes `groups`, `dilation` and `bias`,
  so a depthwise convolution (`groups` = `in_channels`) can be built. In the
  layer editor LeakyReLU takes `negative_slope`, Softmax takes `dim`, and
  Dropout2d is a new layer. DatasetSplit splits a DATASET into `train` and
  `val` with a seeded shuffle, so the same seed gives the same split, and
  `subset` keeps only that many samples for a quick experiment.

### Fixed

- **PPOClipObjective checks its log-probs before using them.** One
  `log_probs_new` against eight `log_probs_old` broadcast into eight wrong
  ratios; it is refused now, naming both shapes. Lists are accepted and the
  result stays float32.
- **GroupRelativeAdvantage groups by id value.** Ids `0` and `0.5` were cut
  to the same integer and merged into one group.
- **Permute reads `dims` the way people write them.** `"(1, 0)"`, `"[1,0]"`
  and `"1 0"` work, and a count that does not match the tensor says how many
  dims it has instead of torch's `permute(sparse_coo)` message.
- **MatMul says which shapes do not fit.** The error names both inputs and
  the two dims that must agree.
- **Conv2dExplicit treats an unset `padding` as its default of 1**, not 0.
- **A label column picked with ColumnSelector scores.** Its `[N, 1]` shape
  went through TrainTestSplit as one-element lists, and a float label column
  printed as `1.0` against CSVReader's `1`; either way Accuracy read 0 with
  no error. TrainTestSplit, the classifiers and Accuracy now take one label
  per row and compare integer classes as integers, and Accuracy refuses a
  probabilities tensor wired in as predictions, naming its shape.
- **ColumnSelector refuses a `columns` list that describes another tensor.**
  The CSV's column names wired to an already-selected tensor picked the
  wrong column by index, with no error.
- **CSVReader strips header names and keeps the target out of the features.**
  A header written `a, b ,y` named a column `" b "` that no typed name could
  match. A target listed in `include_columns` became a feature too, so any
  classifier on top scored near 1.0; that is refused now.
- **An exported script reads the files beside it before same-named
  uploads.** CSVReader, ImageReader, DocumentLoader and TextCorpusDataset
  looked up a bare file name in the upload store first, so on a machine that
  had once uploaded `CF2DINPUT.png` an exported script read that upload for
  every testcase a grader copied beside it. In an exported script a file in
  the working directory now wins; the editor resolves names as before.
- **A CausalLMModel smaller than its tokenizer stops with an error naming both
  sizes** ([#681]). TrainingLoop, PerplexityEvaluate and TextGenerate compare
  the model's `vocab_size` with the tokenizer's before the first batch, for
  example "the tokenizer emits ids up to 50256 but CausalLMModel.vocab_size is
  1000". On MPS the mismatch used to train without an error and report a
  perplexity the data cannot reach; on CPU it failed with a bare "index out of
  range in self". The model also checks its first batch of ids, for datasets
  that do not record a tokenizer.
- **Edu-SelfAttention and Edu-MultiHeadAttention with `causal` on run on MPS
  and CUDA** ([#683]). The causal mask is built on the scores' device, and an
  external `mask` input, in these two nodes and in Edu-CrossAttention, is
  moved there. The Multi-Head-Causal example now runs with the device set to
  mps.
- **MultiHeadAttention's step-through trace shows the layer's own
  computation** ([#686]). The steps now project Q, K and V with the layer's
  weights, split them into heads, scale by the head width, and apply the
  output projection, so the averaged weights and the final output in the
  trace equal the node's `weights` and `output`. The old steps attended over
  the raw inputs with one head.
- **The layer editor's TransformerDecoder layer is causal** ([#688]). Each
  position now reads only itself and earlier positions, in self-attention and
  in the cross-attention over its own input, so a next-token language model
  built from it can no longer see the token it predicts. A `causal: false`
  entry in the layer spec keeps the old full attention.
- **TransformerEncoder and TransformerDecoder nodes give the same output for
  the same input** ([#690]). Their layers ran with dropout on every run,
  although nothing trains these nodes; they now run in eval mode, in the app
  and in exported Python.
- **Right-clicking a box selection opens the node menu** ([#679]). After a
  Shift+drag selection, a right-click on the selected nodes showed no menu, so
  **Collapse to subgraph** could not be reached. The menu now opens for the
  node under the pointer, keeps the whole selection, and collapses it as the
  menu of a Shift+click selection does.
- **A wire the target port cannot take says so** ([#685]). While dragging, the
  line turns red and dashed over a port of an incompatible type, and the
  active wire colour over one it can feed. Releasing it there shows a short
  message naming both types, such as "TENSOR cannot connect to DATASET". A
  release on the empty canvas stays silent.
- **The selected node stays in view when the side panels open** ([#687]).
  Node Config and the Inspector take their width from the canvas, and a node
  on the right half of it ended up past the new edge. The canvas now pans by
  the least amount that brings the selected node back inside. Fit view leaves
  the minimap's column free, the minimap is hidden on a canvas narrower than
  600 px or shorter than 400 px, and a window narrower than 640 px starts with
  the sidebar collapsed unless a choice was saved.
- **KLDivergence averages the per-sample KL for every input shape** ([#707]).
  A 1-D `[V]` input was divided by V under the default `batchmean`, and `mean`
  divided by batch size times V (with a torch warning). A 1-D input is now one
  sample, leading axes are flattened into samples, and `batchmean` and `mean`
  both give the mean of the per-sample KL. `sum` and `none` are unchanged.
- **Edu-LinearRegression applies the same ridge penalty in both modes**
  ([#708]). `gradient_descent` penalised the weights n times more strongly
  than `closed_form` for the same `regularization`. Both now minimise
  ‖Xw + b − y‖² + λ‖w‖², the objective of sklearn's `Ridge(alpha=λ)`, and the
  node's details give that formula.
- **CSVReader stops on a missing target value and keeps integer labels
  integral** ([#709]). An empty target cell became a `'nan'` class and turned
  every other label into `'0.0'`, `'1.0'`. The run now stops and names the data
  rows; the new `drop_missing_target` param drops them and logs which ones.
  Integral labels read `'0'`, `'1'`, and NaN in a feature column logs a
  warning naming the column.
- **The Iris examples fit Normalize on the training split only** ([#713]).
  Tabular Iris feature pipeline, Classify Iris with sklearn KNN and the
  foundations pack's KNN from Scratch on Iris normalised the whole table before
  splitting it, so the test rows shaped the training data. Normalize has a new
  optional `stats` input: wire one Normalize's `stats` into another and it
  applies those statistics instead of fitting. The examples now split first,
  fit on `x_train` and reuse the statistics on `x_test`; the tabular example
  prints the test split's column means. The `stats` output is typed ANY to
  match the dict it carries; LIST let it connect to list inputs that then
  failed at run time.
- **A skip connection taken before an activation keeps its value** ([#694]).
  SequentialModel built ReLU, LeakyReLU, ELU, SiLU, Mish, SELU and Hardswish
  to run in place, so when one tensor fed both an activation and another
  layer (a pre-activation skip into Add), the other layer read the activated
  value and the forward pass and gradients were wrong without an error. The
  caller's input tensor was changed too. The activations now return a new
  tensor.
- **A Transform no longer changes the dataset wired into it** ([#697]).
  Transform installed its pipeline on the dataset object every other
  consumer of that Dataset output also holds, so an untransformed sibling
  branch saw the transform, and two Transforms on one dataset (train and
  eval) both got whichever pipeline came last. Transform now returns a copy
  with the pipeline; the copy shares the samples.
- **Nodes handed the same model take turns** ([#696]). The nodes of one
  level run concurrently, so a TrainingLoop and a sanity-check Inference on
  the same model ran at once: Inference's `eval()` switched Dropout and
  BatchNorm off in the middle of the epoch and changed the loss, and its
  device move could crash the training. Two TrainingLoops on one model
  failed with an in-place autograd error. Nodes in a level that receive the
  same model or optimizer object now run one after another in a stable
  order, and other nodes still run concurrently. A seeded run is unchanged.
  When one model output is trained by more than one TrainingLoop or
  Optimizer, the run logs a warning and `POST /api/graph/validate` lists it
  under `warnings`: the arms share one set of weights, and a fair comparison
  needs one model node per arm.
- **A dropdown parameter set to a value outside its options fails validation**
  ([#698]). Run, `POST /api/graph/validate` and `run_graph.py --validate-only`
  now name the node, the parameter and the allowed values, for example an
  Optimizer `type` of `Adamm`. ModelSaver also refuses an unknown `save_mode` or
  `format` when it runs; before, `save_mode: "statedict"` wrote a full-model
  pickle, and `format: "safetensor"` wrote a PyTorch file.
- **TensorCreate says what is wrong with a malformed `shape`** ([#682]). A
  value such as `abc`, an empty dimension, or a zero or negative one now fails
  with `shape must be comma-separated positive integers (e.g. 1,3,224,224)`
  and the value given, in place of Python's `invalid literal for int()`.
- **ModelLoader loads the weights from a CheckpointSaver file** ([#701]). In
  `state_dict` mode it reads the checkpoint's `model_state_dict` entry, where
  it used to fail with a list of missing and unexpected keys.
- **The Training Pipeline preset trains on the graph's device** ([#699]). Its
  TrainingLoop defaulted to `cpu`, which overrides the device chosen for the
  graph; it now defaults to `auto`. Graphs saved with `cpu` keep it.
- **A model file uploaded with an uppercase extension can be listed,
  downloaded and deleted** ([#710]). Upload accepted `X.PT`, and the list,
  download and delete routes compared the extension case-sensitively, so the
  file was left in the models folder with no way to reach it.
- **Ten built-in nodes describe their ports and params in English**
  ([#693]). RandomForestClassifier, DatasetBatch, RowSelector,
  SyntheticSegmentation, SyntheticSequence, SyntheticShapes, Argmax,
  DiffusionTrainingLoop, DecisionBoundary and ScatterPlot2D showed Chinese
  port and param descriptions in the English UI. The Chinese text moved to the
  zh-TW node catalog, which now also translates input and output
  descriptions, so the Chinese UI still shows it on port hover and in the Docs
  tab. DiffusionTrainingLoop's `device` param uses the shared English
  description.
- **The Chinese UI translates node categories, example categories, new tab
  names and preset descriptions** ([#684]). The node list headings, the
  category line in Node Config, the node card header and the quick search
  read 資料, 張量運算, 傳統機器學習 and so on; acronyms such as CNN and LLM
  stay as they are. Example chips and the gallery's detail pane read 使用範例
  and 模型架構, and an example search matches the category in either
  language. A new tab is named 分頁 2, and the three built-in presets have
  Chinese descriptions in the node list, the quick search, Node Config and
  the preset dialog.
- **An error inside a SequentialModel names the layer that raised it**
  ([#703]). A shape mismatch used to show only torch's message, such as
  "mat1 and mat2 shapes cannot be multiplied (256x1568 and 999x10)". It now
  starts with the layer's id, type and arguments: `layer "fc2" (Linear,
  in_features=999, out_features=10, bias=True): ...`. Merge layers are named
  the same way.

- **A run waiting to start says it is queued** ([#680]). A canvas run that
  waits for another run to release the process-wide seed lock, or a run that
  waits in its device's queue, showed Running with an empty log. The toolbar
  now reads "Queued (#2 on cpu)" or "Queued (waiting for a seeded run)", the
  log records why the run waits and then that it started, and Stop still
  cancels it.
- **A reload no longer leaves nodes marked Completed** ([#714]). After a
  finished run and a reload, nodes kept their Completed or Failed badges while
  the Inspector said nothing was captured. Nodes now restore idle, as the run
  id already did, including the nodes inside blocks. A run still in flight at
  the reload is re-attached and keeps its node states as before.
- **The Template Gallery preselects the first card shown** ([#678]). With no
  card chosen, the detail pane described the first example in the server's
  order, often a card far down the list, and Open in new tab opened that one.
  The pane, the highlighted card and Open in new tab now follow the first card
  on screen, also after a search.
- **Headless runs use the graph's seed** ([#704]). `run_graph.py`,
  `cdui run`, `POST /api/runs`, `POST /api/graph/run/{name}` and app invoke
  read `settings.device` but not `settings.seed`, so a graph saved with a seed
  gave different numbers on every headless run. A run that names no seed now
  takes the graph's, the same rule the device follows; `--seed` and a body
  `seed` still win, and `--no-seed` or `"seed": null` runs a seeded graph
  unseeded. `cdui run` and `run_graph.py` print the seed as `<seed> (graph)`.
  Sweep variants keep the seed the sweep gives them.
- **EnvWrapper follows the run seed** ([#706]). It reset its Gymnasium
  environment without a seed, so Gymnasium drew one from the OS and two runs
  with the same `--seed` started from different observations. A seeded run
  now resets the environment and seeds its action and observation spaces
  from the run seed; an unseeded run still varies. EnvWrapper is also no
  longer served from the canvas cache, which handed a re-run the environment
  the last rollout had already stepped.
- **PolicyRollout drives a Gymnasium environment** ([#705]). An
  `EnvWrapper` environment failed with `'tuple' object has no attribute
  'unsqueeze'`, because PolicyRollout only understood GridWorldEnv's
  `reset()` and 4-value `step()`. It now also takes Gymnasium's
  `(obs, info)` reset and 5-value step, turns numpy observations into float
  tensors and ends an episode when it is terminated or truncated; GridWorld
  rollouts are unchanged. An environment with neither API, and a policy whose
  input size does not match the observation (such as the default
  `DQN(state_dim=4)` on a 4×4 GridWorld), now get an error naming the
  expected API or both sizes.
- **DDPMSampler samples with the schedule the model was trained on**
  ([#691]). The sampler's defaults (20 steps, `beta_end` 0.02) differed from
  DiffusionTrainingLoop's (160 steps, `beta_end` 0.05), so a fresh pair of
  nodes produced faded samples without any warning. The defaults now match,
  DiffusionTrainingLoop records its schedule on the trained model, and the
  sampler uses that schedule and logs a warning naming any of its own
  schedule params that differ. The built-in examples set matching params and
  sample the same images as before.
- **DataMixDataset can mix corpora at the ratio its weights give** ([#695]).
  In `interleave` mode every row of every corpus is used once, so the output
  share is always the corpus sizes and the weights only affect the order. The
  new `ratio` mode returns `total_rows` rows (0 = the sum of the corpus sizes)
  split by the weights, repeating or subsampling rows as needed, in an order
  fixed by the seed. `interleave` stays the default, and the node and
  `weights` descriptions now say what the weights control in each mode.

## [2.9.0] — 2026-10-11

### Added

- **A getting-started guide in Settings**. **Settings → Getting started
  guide → Start** frames one area of the screen at a time (the node list, the
  side panels, the canvas, Run, the device, Templates, the results panel,
  Settings and shortcuts) with a one- or two-line card. Next / Previous or the
  arrow keys move between them, Escape leaves, and an area not on screen is
  skipped.
- **Seven examples that run offline** ([#673]). Three in **Training** train
  on generated data in under a minute on a CPU: **LSTM remembers the first
  token** (a recall task the test split was never trained on), **Segment
  shapes pixel by pixel** (per-pixel classes, scored against the 0.89 an
  all-background answer gets) and **Train a DDPM on blobs** (train, then
  sample new images). Four in **Concepts**: **Six classifiers on two moons**,
  **Causal attention from scratch** with one operation per node, **Reward
  hacking via a shortcut** with its control, and **One GRPO step on
  rollouts** from a grid world to the clipped loss. Each explains itself in
  bilingual notes, and every number a note quotes is held by a test.

### Changed

- **Explanations sit behind a "?" instead of under every control**. Settings
  rows, each parameter's description and range, and a node's longer details
  now open from a small **?** on hover, keyboard focus or tap, rewritten as
  one short line. The node's one-line summary stays on screen. The **?** works
  beside a disabled control, where a hover title never showed.
- **Switch picks its input from a param, grows as it is wired, and stops
  instead of guessing** ([#655], part of [#562]). A new `selector` param picks
  the input, so a fixed choice no longer needs a constant node wired in;
  wiring the `selector` port still works and overrides the param. Wiring the
  last empty input adds another, up to 16. An index that is out of range, not
  an integer, or names an unwired input now stops the run with an error where
  it used to forward `input_0` without a word, and Run and Export refuse a
  `selector` param like that before anything runs. The output takes the type
  of the wired inputs, so the canvas and validation check what it feeds, and
  inputs of different types are refused. A bypassed Switch forwards `input_0`
  where it used to forward its selector. Saved graphs keep their four inputs
  and wires.
- **A Switch set by its param skips the branches it does not pick**
  ([#656], part of [#562]). Nodes whose values reach only inputs the param
  does not select are left out of the run, the exported Python script and
  every item of a Map: they do not train, download, write files or fail the
  run. They are still checked for wiring and types first. Their cards, the
  Inspector, the Runs panel and `cdui` say **not selected**, and a block with
  nothing selected inside says so too. A node that also feeds anything else
  still runs. A Switch set by its `selector` port decides during the run, so
  every input it has still runs first.
- **The node list's default width grows with the type size** ([#502]). At
  its default width every node summary fits, at any window width and at the
  Small, Default and Large font settings, in English and zh-TW: from 273px
  for a 1366px window on Default up to 352px for a 2560px window on Large. A
  width you set by dragging the splitter is kept as it was.
- **Delete in Source Control and the Graphs tab turns red when you point at
  it** ([#426], [#430]). The red border or rule it already had stays, so the
  cue does not rest on colour alone.

### Fixed

- **The Inspector waits for a run to end before saying a node has nothing**.
  With the Inspector open during a run, a node that failed mid-run read "Run
  data expired", and a node the run left out could read "Not in the last run"
  when the run's end reached the editor before that node's status did. Rows
  now ask again once the run is over or the node's status changes, so they
  read "Failed in the last run" or "Not selected by a Switch" as they should.
- **A wire dropped on an input that already has one replaces it** ([#657],
  part of [#562]). The input kept both wires before, and the run then read
  whichever wire came last in the saved file, which the canvas does not show.
  Dragging, click-to-connect and moving a wire now take the input over in one
  undo step; one output still feeds any number of inputs, and Start triggers
  are unchanged. A plugin's `connect` operation does the same and lists the
  wire it replaced in `replaced_edge_ids`. Collapsing a selection whose input
  is fed by more than one wire, one of them from outside the selection, is
  refused with a message saying which to fix, since only a graph saved before
  this change can still have one.
- **An input fed by several wires is refused everywhere, with a Switch to fix
  it** ([#658], closes [#562]). Run, Export as Python, `POST /api/graph/validate`,
  saving a preset and a Map running an old preset now refuse a data input with
  more than one wire, naming the node and the input. Before, the run read
  whichever wire came last in the saved file and the script copied it, so
  reordering the file could change the result while the canvas looked the
  same. Opening such a graph shows a notice with **Insert Switches**, and each
  Run refusal has **Insert Switch**: the wires go into a new Switch in file
  order with its selector on the last one, so the result is what it was.
  Several wires meeting at one input inside a block, or into a bypassed node,
  are found too.
- **The live training chart draws the validation loss** ([#665]). With a
  `val_dataloader` wired, `TrainingLoop` already sent `val_loss` with every
  epoch, and the **Training** tab dropped it: the chart had one curve and the
  table one loss column. It now draws `train_loss` and `val_loss` with a
  legend and lists the validation loss per epoch. A run without a validation
  loader looks as before.
- **A heatmap row with all its weight on one cell is drawn at the peak**
  ([#666]). With row-normalised colours, as attention weights use, a row with
  one non-zero cell and zeros elsewhere was drawn in the mid-ramp colour that
  means "uniform, no peak". Row 0 of every causal attention map is such a row,
  so the sharpest row in the map read as the flattest. It is now drawn at the
  top of the ramp; a row of several equal weights keeps the neutral colour.
- **Error messages fill a placeholder they use twice** ([#667]). The
  shape-mismatch hints named the numbers twice, once in the diagnosis and once
  in the fix, and only the first was filled: a Linear mismatch ended with
  "change in_features to {got}". Every occurrence is filled now, in both
  languages.
- **The results panel shows the log when there is no training to show**
  ([#671]). The panel's tab is shared by every canvas tab but the log is not,
  so after switching to a graph that trains nothing, starting a new run or
  clearing the log, the panel stayed on the disabled **Training** tab and hid
  the run's output. It now goes back to **Log**; **Runs** stays where it is.
- **BradleyTerryTrain gives the same result every run** ([#675]). It seeded the
  process-wide random generator and then built its network from it, so two of
  them in one graph without a run seed, such as a shortcut arm beside its
  control, reseeded each other and trained from different weights on each
  run: the shortcut arm's final holdout accuracy moved between 0.75 and 0.78.
  The weights now come from the node's `seed` alone and are the ones a single
  node gave before.
- **Importing a `.cduiworkspace` keeps a tab that one undo would refill**
  ([#625]). A lone tab emptied with Clear Canvas was closed by the import,
  together with its undo history; it now stays beside the imported tabs.
  Ctrl+Z after Clear Canvas brings back the graph's saved file, name,
  description and device along with its nodes, so Ctrl+S saves in place
  again. Clear Canvas inside an open block no longer scrambles the undo
  history, and its confirm now says Ctrl+Z undoes it.
- **Ctrl+S keeps a block or tab name you are still typing** ([#620]). In the
  block breadcrumb and the tab's name box, Ctrl+S applies the name as Enter
  does and then saves; before, the file kept the old name. Undoing a block
  rename puts the old name back on every card of the block, and a block
  renamed two levels deep renames its other copies at once.
- **Export as Subgraph works on a canvas with a preset card** ([#618]). The
  card is copied in as its own nodes with its settings, where every try used
  to fail with a 500. A bypassed node is left out and wired past, the new
  preset's settings read in the order data flows with a repeated type
  numbered, and a refused name opens the name box again with the reason
  under it. The refusals are in your language, and zh-TW calls a preset
  預設組合 everywhere.
- **An exported preset shows no made-up difficulty, and a run is listed
  under its tab's name** ([#623]). A preset with no difficulty tag shows no
  badge, the badges and the search read 入門 / 中級 / 進階 in zh-TW, and the
  Runs panel lists a run under its tab's name, cut to 64 characters. A sweep
  left unnamed takes the tab's name, and its runs read `<name> #1`, `#2`, ...
- **A note inside a block no longer breaks the graph** ([#624]). A block
  holding only notes counts as empty and gets the empty-block refusal, and a
  note beside real nodes is ignored by validation and Export as Python. An
  exported script that needs a plugin which is installed but fails to load,
  or whose files are gone, says which and gives a command that works. Run no
  longer adds an English toast per wire on a node of an unknown type.
- **A wire that already exists is never added twice** ([#619]). Dropping,
  clicking or moving a wire onto ports it already joins connects nothing.
  While a trigger wire is moved, the card it is leaving turns red, and a
  selected card keeps its green entry-point outline. The Inspector no longer
  leaves the previous node's rows when one output feeds two inputs.
- **The Inspector and Node details work inside a block** ([#621]). A node
  inside an open block shows the values it captured, in each copy of the
  block, where every row read "Run data expired". A node the last run did
  not include reads "Not in the last run", one that failed reads "Failed in
  the last run", and a run made with Record node outputs off says to turn it
  on. Plugins get `instanceId` on each level of `api.graph.getView().path`.
- **Graphs, blocks and new tabs open framed on screen** ([#622]). A graph is
  framed by its nodes' real sizes, so a tall note is no longer cut off;
  entering a block frames its nodes and leaving it restores the view
  around it. A new tab starts at zoom 1, an empty block says it is empty
  instead of showing the gallery, and a double-click on a starter or
  template opens it once.
- **A heatmap card draws any tensor, and a card that fails to draw no longer
  stops the page** ([#635]). A 1-D tensor draws as one row, NaN and ±inf as
  grey cells, a 0-D tensor as one cell, and an empty or 5-D tensor says so.
  A card that still throws while drawing becomes a small box naming the
  node, and the rest of the editor keeps working.
- **Collapsing or expanding nodes inside an open block keeps its ports and
  wires** ([#636]). The block no longer loses the port and the outer wire a
  collapsed or expanded node stood on, and Run prints the same before and
  after. Expanding a block card wired from Start keeps that wire.
- **One Ctrl+Z after Delete brings a node back with its wires** ([#637]).
  This also holds for several nodes at once, for a block card and inside an
  open block; redo deletes them again in one step.
- **Run from inside a block runs the whole graph** ([#638]). Since 2.8.8 it
  stopped with "No entry points defined". Refusals name the open block's
  card and **Show** works inside a block, the log names inner nodes, and
  after Stop a block's card reads interrupted.
- **An exported Map runs its preset where that preset is not installed**
  ([#639]). The script carries a copy of each preset its Map nodes run, so
  `python x.py` on another machine prints what the canvas printed. A Map
  naming a preset this install does not have is refused before the run.
- **An install log opened late says how many lines it missed** ([#489]). The
  Package Center and Plugin Center activity panes show one notice instead
  of silently starting mid-log, and `cdui packs install` / `remove` print
  their follow-up lines on stderr beside the error.
- **A plugin's `auto_layout` and a tab switch in one handler frame each tab
  by its own graph** ([#522]).
- **Every plugin uninstall shows a reinstall command that works for its
  source** ([#506]): a catalog name, `owner/repo@ref`, or `cdui plugin link
  <path>`, the same in the Plugin Center and `cdui plugin uninstall`.
- **Modals stay usable in a narrow window, and the shortcuts sheet opens over
  panels** ([#490]). The scatter, heatmap, preset and Custom Nodes windows
  keep their close button and actions on screen at 375px; `?` over a panel
  opens the shortcuts sheet on top, and Escape closes only the sheet.
- **A tensor too large to send shows a bounded preview of any rank**
  ([#640]). The Inspector and Node details show its leading part, with a
  second line naming the slice and how many values are shown, where they
  used to fail with a 413 or 400.
- **A sweep ranks by one node's metric** ([#641]). An objective can name the
  node (`objective.node_id`); **New sweep** gains an **Objective node** field.
  When several nodes log a name-only metric, the variant is left unranked and
  marked Ambiguous. JSON and CSV exports carry the node and any ambiguity.
- **An open block shows each inner node's run status** ([#654]). Inner nodes
  show running, completed, cached, error, interrupted or bypassed in each
  copy of the block, a bypassed node says so in the Inspector, and Steps and
  Backward on a block or preset card list what its inner nodes recorded.

### Internal

- **A real browser checks the save, run, inspect and export round trips**
  ([#642]). `pnpm e2e` in `frontend/` runs them in Chromium against the
  production build and an isolated backend, and the new Browser Workflow
  Checks workflow runs them on every pull request.
- **A zh-TW docs page whose headings or anchors drift from its English twin
  fails the docs build** ([#399]). `pnpm check:locale-parity` in `docs/`
  runs the same check.
- **The FlowCanvas, Toolbar and SettingsPopover tests print no act()
  warnings** ([#652]), and the warning budget drops to 462.

## [2.8.9] — 2026-10-05

This release makes the canvas show the numbers the exported Python script
prints, which is what a graded exam compares. The Random seed is now saved in
the graph file and comes back on Open and Import, and a tab that Import opens
keeps the seed of the tab you were on. **Persist weights between runs** now
defaults to off, so every Run trains from a fresh model, as the script does.
Every tab already open in your browser comes back with it off once; if you
had turned it on on purpose, turn it on again. Cached results are kept per
seed, a seeded DataLoader shuffles the same way on every Run, and a cached
dataset augments every Run the way a fresh run does. The edu pack's FFNLayer
and TrainAndEvaluate give the same numbers on every Run even with no seed set:
the numbers seed 0 gives.

Typing and editing a graph by hand no longer loses input. Number fields take
negative and half-typed numbers; in the CF201 rehearsal "-1" was stored as 1,
and a kernel with negative weights scored 0/25. Ctrl+Z undoes one parameter
edit and Ctrl+Shift+Z redoes. Ctrl+S saves the graph in every mode, not only
with a project folder open, and never opens the browser's "Save page as". A
new TextInput starts empty, node search lists the exact name match first, and
the Start trigger is easier to grab, connects when dropped anywhere on a card
and is no longer deleted by a press beside it.

Export Python asks for a file name when the tab was never saved, and that
name becomes the name of the file, the graph inside it and the tab. A saved
graph exports under its saved name without asking. An exported script loads
the bundled plugin packs it needs by itself, and a parameter a graph file
leaves out runs at the node's declared default on the canvas, in `cdui run`
and in the script alike. When Run or Export refuses a graph, the toasts are in
your language, name the node by its title and select it with **Show**. A
trigger wired into a preset card now runs the card.

Two changes affect installs. The installers and `cdui update` stop with a
message when they cannot find the latest release, instead of installing
`main`; `CODEFYUI_RELEASE_TAG=<tag>` and `CODEFYUI_FORCE_BUILD=1` choose
explicitly. Presets made with Export as Subgraph are saved to
`backend/data/presets/` (`CODEFYUI_USER_PRESETS_DIR` moves it), outside the
code folder that `cdui update` checks out; presets older versions exported
into `backend/app/presets/` still load.

### Added

- **The welcome screen can open a saved graph or import a file**
  ([#615]). With no tab open it offers New blank graph, Open a saved
  graph, Import... and Browse all templates.
- **Validation errors name the node in your language and jump to it**
  ([#591]). Run and Export as Python refusals show the node's card title and a
  **Show** button, and the next Run replaces the toasts instead of stacking
  them. `POST /api/graph/validate` also returns `issues` beside `errors`.

### Changed

- **Persist weights between runs is off by default** ([#583]). Every tab
  already open comes back off once; while it is on, the run log says the
  results may include training from earlier runs.
- **The Random seed is saved in the graph file** ([#582]). Save writes
  `settings.seed`, Open and Import restore it, and a new tab starts with the
  seed of the tab you were on.
- **Export as Python and Export as JSON ask for a file name when the tab was
  never saved** ([#584]). A saved graph downloads under its saved file name
  with no question, and Save As renames the tab to the name typed.
- **One name for a graph, its tab and its exports** ([#617]). The name
  typed at export goes into the file (`GRAPH_NAME`, `"name"`) and onto the
  tab, a rename in the Graphs panel relabels open tabs, and Save As opens with
  the name filled in.
- **Ctrl+S saves the graph in every mode** ([#607]). It works without a
  project folder and from a parameter field, does nothing while a dialog is
  open, and never opens the browser's "Save page as".
- **The installers stop instead of installing `main` when no release is
  found** ([#580]). They try the GitHub API, then the release page; a tag in
  `CODEFYUI_RELEASE_TAG` is always installed, and `CODEFYUI_FORCE_BUILD=1`
  installs `main` on purpose.
- **Exported presets are saved to `backend/data/presets/`** ([#613]).
  `CODEFYUI_USER_PRESETS_DIR` moves the folder; presets older versions wrote
  into `backend/app/presets/` still load.
- **A new TextInput starts empty** ([#576]). The example sentence is now the
  grey hint; a TextInput already on a canvas or in a file keeps its text.
- **Node search lists the exact name match first** ([#578]). The Nodes tab and
  quick search rank names before descriptions, and the Chinese UI also
  searches the Chinese descriptions.

### Fixed

- **Number fields accept negative and half-typed numbers** ([#575]). "-1" in a
  parameter, a kernel cell or a layer parameter was stored as 1, and a cleared
  field no longer stores NaN.
- **Ctrl+Z undoes one parameter edit, and Ctrl+Shift+Z redoes** ([#581]).
  Typing into one node is one undo step, and the shortcuts work with Caps Lock
  on.
- **The Start trigger is easier to grab and connects when dropped anywhere on
  a card** ([#579]). A second drop on a card Start already triggers adds no
  duplicate wire.
- **A press beside the Start diamond no longer deletes the entry point**
  ([#614]). Wires are picked up only by their target end, and a moved
  trigger wire released on another card moves to that card.
- **A trigger wired into a preset card runs the card, on the canvas and in
  Export Python** ([#585]). A card with nothing to start, or an edge on a port
  the card does not expose, is refused with one sentence.
- **A trigger into an empty block is refused, naming the block**
  ([#610]). An exported script that needs an installed but disabled
  third-party plugin says to enable it rather than install it.
- **A seeded run shows the numbers its exported script prints** ([#586]).
  Rerunning an edu MLP no longer trains the already-trained layers again, and
  cached results are kept per seed.
- **A seeded DataLoader shuffles the same way on every Run** ([#589]). It now
  shows Completed instead of Cached on later Runs.
- **A cached dataset augments every seeded Run the way a fresh run does**
  ([#612]). RandomCrop and the other augmentations give Run 2 and later
  the numbers of Run 1 and the script; DatasetBatch is no longer cached.
- **A parameter left out of a graph file runs as its declared default
  everywhere** ([#587]). The canvas, `cdui run`, the API, apps and exported
  scripts agree; DataMixDataset's `weights` default is now empty (equal
  weights).
- **ModelLoader and CheckpointLoader with no file chosen say so** ([#587]).
  They no longer load a stray `model_weights.pt` or `checkpoint.pt`.
- **An exported script loads the bundled plugin packs it needs by itself**
  ([#588]). A bare `python <file>.py` runs edu, foundations, deep, stats and
  rl nodes; a pack that is missing is named with its install command.
- **Export as Subgraph leaves out Start, its trigger wires and notes**
  ([#613]). A preset made from a canvas with Start runs, a canvas with
  notes exports instead of failing with 500, and plugin presets stay in the
  palette.
- **Graphs open into the empty tab, framed** ([#615]). A saved graph
  clicked in the Graphs panel fills an empty tab, a starter never replaces a
  graph, and a graph opened while the config panel is open fits the canvas.
- **Closing an unchanged tab no longer warns "This cannot be undone"**
  ([#616]). A tab that matches the file it was opened from or saved to,
  or was only run, closes without asking.
- **The run log keeps Print's line breaks and spacing** ([#577]). DataFrames
  and padded tables show line by line.
- **Text printed inside a preset card or a block shows in the Execution Log**
  ([#611]). The line is tagged with the box and is the text the exported
  script prints.
- **The Inspector says "No value this run" for a port a node left empty**
  ([#608]). Such a port answers 204 instead of 404 and no longer reads
  "Run data expired"; Start's trigger output is no longer listed.
- **The zh-TW run log, node formulas and dialog messages read properly**
  ([#609]). The log's status lines are in Chinese, formulas are typeset
  in the palette and quick search, and Chinese text is no longer slanted.
- **The SequentialModel card shows its layer count again** ([#606]).

### Internal

- **A backend test no longer writes `cap-probe.json` into the real graphs
  folder** ([#605]).

## [2.8.8] — 2026-10-04

This release closes the places where a student could lose work, get stuck or
fail to hand in a graph during a graded exercise. Importing a graph file no
longer replaces the graph in front of you: it opens in a new tab unless the
current one is empty. Only one browser tab edits the workspace at a time, so
a second or forgotten tab can no longer overwrite the other one's autosave,
and a tab that wakes from a freeze cannot save over newer work. A render
error now shows a recovery screen with a backup download and a fresh start
instead of a blank page, and autosave stops at that moment so the last good
save survives.

A run the server has ended now ends in the tab too: after a server restart
the tab says the run was interrupted and its cards stop showing Running, and
a double-click on Run starts one run. A data wire dropped near a card's
top-left corner no longer lands on the hidden trigger handle, which used to
make a graph that looked wired fail validation and export. Ports of preset
cards and blocks show their data after a run instead of "Run data expired",
and a graph loaded from a file gets every parameter its nodes' definitions
have a default for, so the textbook's I1-2 kernels work after Import.

Export Python warns, without refusing, when a file parameter holds an
absolute path that will not exist on another computer, and the node's file
field shows that stored value. A graph whose block triggers a preset card
exports instead of failing with a server error. A new test module pins the
shape of the exported script that graders read: the parameter literals, the
single JSON answer line on stdout, the exit codes and file lookup in the
working directory.

### Added

- **Export Python warns about absolute file paths** ([#557]).
  `POST /api/graph/export` returns an additive `warnings` list beside the
  script, one entry per file parameter (`DATA_FILE`, `IMAGE_FILE`,
  `MODEL_FILE`) of a node the script runs whose value is a drive, UNC, rooted
  or POSIX absolute path, naming the node and every block or preset it sits
  in. The toolbar downloads the script and then shows a warning that stays
  until the next export, a tab switch or the last tab closing. The script
  itself is unchanged. A file field whose stored value is not in the upload
  list now shows that value, marked "Not in uploads", instead of the empty
  placeholder.

### Fixed

- **Import opens a graph file in a new tab, never over work** ([#550]). The
  active tab is filled only when it is empty and was opened by the user;
  otherwise a new, active tab named after the graph opens, and the view is
  fitted to the graph. At the 32-tab limit the import is refused and nothing
  changes; a file that fails leaves no empty tab.
- **A data wire can no longer connect to the hidden trigger handle**
  ([#551]). Only a Start trigger connects to `__trigger`, for new wires,
  click-to-connect, moved wires and the plugin `connect` operation.
- **A run the server has ended ends in the tab** ([#552]). A terminal
  re-attach, a refused Stop, a refusal that names no live run, a dropped
  execute frame and a graph refused as too large all leave Running with a
  reason; cards still showing Running after an interruption are marked
  interrupted. Startup recovery writes the same stop event a graceful
  shutdown writes, so a replay ends. A second Run while the first is being
  checked is ignored, and switching tabs during that check no longer wipes the
  other tab or sends its changed nodes.
- **Preset card and block ports show their captured data** ([#553]). The
  engine records an alias from each container port to the inner port that
  produced it; the outputs routes follow it, the value is stored once, and a
  missing capture still answers 404. Inside an open block the inner nodes'
  data and status are still missing ([#559]).
- **Only one browser tab edits the workspace** ([#554]). Other tabs show a
  read-only overlay with **Edit here**, which lets the editing tab save, stop
  and hand over. Every write checks an editor record inside its own
  IndexedDB transaction, so a tab that was overtaken while frozen cannot save
  over the new editor's work. Plain-http LAN hosts use BroadcastChannel.
- **A render error shows a recovery screen instead of a blank page** ([#555]).
  The screen offers **Download backup** (a `.cduiworkspace` read straight from
  storage), **Reload** and **Start with an empty workspace**, which keeps the
  oldest and newest copy of the old tabs aside and changes nothing unless a
  copy reads back. Autosave stops when the error is caught.
- **A graph loaded from a file gets its nodes' default parameters** ([#556]).
  Import, saved graphs, examples, workspaces, autosave restore, insert and
  paste fill every parameter a node's definition has a default for, without
  overwriting stored values or touching secrets; a list that arrives late
  fills once. A file that left a parameter out now runs with the value the
  panel always showed for it.
- **Export Python no longer fails with 500 when a block triggers a preset
  card** ([#560]). The exporter maps a trigger into a card to the card's
  nodes, so the script runs the nodes the engine runs. The engine still drops
  a trigger wired into a preset card ([#561]).

### Internal

- **The exported script's contract with graders is pinned by tests**
  ([#558]). `backend/tests/test_export_contract.py` exports synthetic graphs
  through the editor's route and runs them as a judge would: the parameter
  literals readable with `ast`, one sorted-key JSON answer line on stdout,
  exit codes 0, 1 and 2, and bare file names found in the working directory.

## [2.8.7] — 2026-10-02

The Runs panel can start and follow a parameter sweep. New sweep offers the
graph's top-level integer, float, boolean and select parameters, runs every
combination of the values you list or a random sample of them, and says how
many runs that makes before you start. While it runs, the panel follows each
run and draws the objective curves, and Stop ends the runs that have not
finished. Afterwards the table marks the best run, sorts by rank, status or
objective and downloads the server's CSV, and each run links back to its
sweep. Until now a sweep could only be started through the API.

A preset that a graph carries with it now stays with that graph. When such a
preset was used only inside a block, the editor lost its definition the next
time it refreshed the node list, and the saved file then failed to open, run
or export with "Unknown preset". Each graph now keeps the definitions it uses
and runs its own copy ahead of an installed preset of the same name, also
after the installed one changes. A graph whose own definition cannot be read
is refused, with the preset's name, instead of silently running the installed
one. Keys typed into a preset card stay out of saved files, exports, autosave
and the run history.

When a Package Center restart does not start or does not come back, the
overlay now offers Return to CodefyUI beside Reload, which keeps the open
canvas, undo history, Log and session-only API keys. WordVector refuses an
empty word source and names it. During a pack or plugin install the first
Ctrl+C asks the install to stop and says so, and a second press ends the
command, except while a plugin's files are being put in place.

For plugin authors, `workspace.tabs()` and `workspace.snapshot(tabId)` now
include each tab's `view`, so a plugin can tell before it writes that a
background tab is open inside a block; `apiVersion` stays 5, and older
editors leave the field out. `GET /api/plugins/{id}` answers for a disabled
plugin instead of saying its files are missing.

### Added

- **The Runs panel can create, watch and compare grid or random parameter
  sweeps** ([#140]). New sweep offers the graph's top-level integer, float,
  boolean and select parameters, also while a block is open, and previews the
  exact number of runs. Past the server's default limits it warns and names
  the setting that raises them, and the server's own refusal is shown. The
  sweep view follows status and objective curves, also after the panel is
  closed and reopened, stops the remaining runs, shows the comparison table
  sortable by rank, status or objective with the best run marked, and
  downloads the server's CSV. A run started by a sweep links back to it. The
  objective defaults to `train_loss`, which the built-in training loop logs.
- **A plugin can see whether any named tab is open inside a block before it
  writes** ([#397]). `workspace.tabs()` and `workspace.snapshot(tabId)` now
  include that tab's live `view` (a `GraphView`), also for a background tab,
  so a plugin can explain or defer an `editing_subgraph` refusal instead of
  learning about it from the rejected write. Still apiVersion 5: editors
  before 2.8.7 leave the field out. The plugin docs now also say that
  stepping into or out of a block advances the tab's revision.

### Changed

- **A graph runs its own copy of a preset ahead of an installed preset of the
  same name** ([#541]). A graph saved with a copy of an installed preset now
  runs that copy when it is reopened, even if the installed preset changed
  later; 2.8.6 ran the installed one. A card pasted or inserted from another
  graph is drawn from the definition the destination graph uses.

### Fixed

- **Portable presets referenced only inside a block survive a node-list
  refresh, save and reopen** ([#541]). Each document owns the definitions it
  references and saves only those. Save, autosave and every export blank a
  preset's SECRET slots by every same-name definition the editor has seen,
  so a key typed against one graph's definition stays out of another graph's
  files. Run sends only the keys the server blanks in the run it stores, and
  the stored run also withholds a preset card value that no inner node type
  declares. An inner node whose type is not in the node list, for example
  while the list is still loading or after its plugin is disabled, keeps its
  settings.
- **A graph whose own definition of a preset it uses cannot be read is refused
  instead of running the installed one** ([#541]). Run, app publish and app
  invoke name the preset and the first parse error, and the server withholds
  every value of that preset's cards from the runs it stores, finished runs
  included at the next start. An embedded definition may leave out
  `category`, `description`, `tags` and the exposed lists, which default as
  in a preset file; one without a name, nodes or edges cannot be read. Save
  and Python export reject such a graph with a request error (422) where
  2.8.6 silently saved an installed preset of the same name in its place. A
  broken definition no card uses does not stop a run, and none stops autosave
  or blanks the editor.
- **A failed Package Center restart no longer forces a page reload**
  ([#490]). When the old server is still answering after 30 seconds, or no
  server has come back after ten minutes, the overlay offers **Return to
  CodefyUI** beside **Reload now**. Returning keeps the open canvas, undo
  history, Log and session-only API keys, re-reads the pack list and gives
  focus back; reload once the server is back to use what it installed. The
  activity banner no longer says "Installed." before the restart has run,
  and Run reaches a server that restarted with a new session token.
- **WordVector now refuses an empty word source at the node that can explain
  it** ([#487]). A blank `words` box or a connected `tokens` input that
  produced no words used to make the node succeed with an empty tensor,
  leaving a downstream node to fail without that context. The two cases now
  name the empty box or upstream source; a non-empty list made entirely of
  out-of-vocabulary words remains a valid empty lookup.
- **The plugin detail route no longer says a disabled plugin's files are
  missing** ([#521]). `GET /api/plugins/{id}` returns a disabled plugin's
  manifest, README, lockfile entry and an empty node list. A lockfile entry
  whose directory or manifest is really gone still returns 404, now with the
  coded `missing_files` detail instead of an English sentence, and a README
  that is not UTF-8 comes back empty instead of failing the request.
- **Pack and plugin installs no longer print from the Ctrl+C handler through
  Python's buffered stdout** ([#489]). In a terminal the first press says
  "Cancelling..." at once; with output redirected, it is said at the
  install's next check. A second press ends the command immediately with exit
  code 130, skipping cleanup, except once a plugin's files are being put in
  place and recorded, where the install always finishes. On Windows, a step
  blocked in a network read or in a wait for a child process still holds both
  presses until that call returns.

## [2.8.6] — 2026-09-24

An API key typed into an LLMChat key field is used when you press Run.
From 1.4.0 on, the editor sent the run with the field blank, so the run
failed for want of a key, or used and billed the server's environment key
without saying so. The field now wins over the environment key, as the docs
say; clear it to use the environment key. The key still stays out of saved
graphs, every export, autosave and the run history, now also for a node
inside a block whose type has left the node list, and for a node whose type
the server does not know.

The Auto Layout menu in the toolbar opens for the first time, and every
toolbar menu closes when you press the canvas. On an empty tab, a node
dropped on the example gallery lands on the canvas, Delete works on the
first press after a shifted key such as `?`, and a Shift+drag box selection
no longer selects page text, so Ctrl+C copies the nodes. A node that writes
text shows its latest lines on its card while it runs, and a long LLMChat
answer keeps moving there to its end without filling the run database. The
summary above a git diff lists a setting changed in a placed preset's
Configure window.

In Traditional Chinese the page declares its language, so a screen reader
reads it with a Chinese voice, and a running card's epoch, loss and
embedding captions are in Chinese. The Custom Node Manager keeps keyboard
focus through Enable, Disable and Delete, and a running tab says so to a
screen reader. `cdui run` now prints each node's progress, and on Windows
Ctrl+C ends a `cdui` command with exit code 130. LogisticRegression and
SVMClassifier stop passing arguments that scikit-learn is removing.

For plugin authors, `api.http.fetch` no longer sends the session token to
another server: a POST, PUT, PATCH or DELETE to another origin now rejects,
so a plugin that posts to a third-party API has to use `window.fetch` for
it. A plugin made with `cdui plugin new` now passes the install scan, a
refused file's message names the line and gives advice that works, and the
template repository's SDK copy is up to date at apiVersion 5. A plugin's
`auto_layout` moves the view as the toolbar's Layout All does, and the
plugin routes answer a plugin that is not installed with the same
`not_installed` code, so the Plugin Center says so in the user's language.

On a server that a class or a team shares, a second server on the same
data now refuses to start, where it used to rewrite the session token and
mark the running server's runs interrupted; two servers run from one
install each need their own `CODEFYUI_USER_DATA_DIR` and
`CODEFYUI_DB_PATH`. Two runs that use the same sentence model no longer
encode on it at once, which could crash or embed text at the other run's
token cap.

An upload whose name Windows cannot store, such as `run 12:30.csv`, is
refused with a 400 on every OS, where a Windows server answered 500 or
replaced another file, and a custom nodes directory outside the install
loads. A NUL in a file name is refused instead of answering 500, a failed
token fetch while the server restarts no longer leaves saving broken until
a reload, and a sweep cancel counts only the runs that finished.

For contributors, every pull request builds the docs site in both
languages, backend tests no longer overwrite the real session token, and a
frontend test that adds React act() warnings fails CI. CONTRIBUTING.md says
how open issues are ordered, and the Architecture page covers the frontend.
Releases are checked too: a release PR with a half-promoted `CHANGELOG.md`
fails, and Release Build refuses a tag that the file does not name or date
on the tag's UTC day.

### Added

- **A node that writes text shows its latest lines on the card while it
  runs** ([#486]). TextGenerate, HFTextGenerate and LLMChat sent the text
  written so far in every progress frame, and nothing drew it: the card
  showed a dot and **Running...** until the answer was done, about a minute
  for the local model on a laptop CPU. The footer now shows the last three
  lines, newest at the bottom, without making the card wider, and an
  embedding node shows its `Embedding N/M` count the same way. A custom node
  gets this by putting a `text` string in its progress dict. A new run no
  longer starts with the previous run's last frame on the card, and a frame
  too large for the server's 128 KB event cap no longer knocks the node out
  of its running state or adds a "progress" line to the Log. A long LLMChat
  answer keeps moving on the card until it ends ([#523]), and the full
  answer is on its output.

### Changed

- **`api.http.fetch` refuses a POST, PUT, PATCH or DELETE to another
  origin** ([#482]). It added the session token header to every such request
  whatever the URL, so a plugin that called a third-party API through it
  sent the token there whenever that API's CORS preflight allowed the
  header. It now resolves the URL the way `fetch` does and, unless it is the
  editor's own origin, rejects with a `TypeError` before the token is read;
  nothing is sent. Calls to CodefyUI's own paths, such as `/api/llm/chat`,
  and GET, HEAD and OPTIONS to any origin work as before, and a `Request`
  passed without `init.method` is judged by its own method. This is
  hardening, not an isolation boundary: plugin code runs in the editor page
  and can still reach the token another way. The plugin contract, the
  scaffold's SDK copy and the plugin reference state the rule.

  **Breaking** for a plugin that posts to another server through
  `api.http.fetch`: the call now rejects with a `TypeError`, and the plugin
  must call `window.fetch` for that server.
- **`GET /api/plugins/{id}`, `POST /api/plugins/{id}/enable` and
  `POST /api/plugins/{id}/disable` answer a missing plugin with
  `{"code": "not_installed"}`** ([#415]). The `detail` of their 404 was a
  sentence, `Plugin 'x' is not installed`, where `DELETE` and
  `POST /api/plugins/{id}/update` already sent the code. The status is still
  404. The code lets the Plugin Center word the toast for an out-of-date
  row's Enable or Disable switch in the user's language; it showed the
  server's English sentence, in the zh-TW interface too.
  `GET /api/plugins/{id}` still answers a plain-text 404 for a plugin that
  is in the lockfile but disabled or missing its files.

  **Breaking** for a client that reads `detail` as text: these three 404s
  now carry an object, `{"code": "not_installed"}`.
- **A plugin's `auto_layout` moves the view as the toolbar's Layout All
  does** ([#401]). The op laid the graph out and left the view where it was,
  so a plugin that laid out the tab on screen, as Graph Copilot does after
  every structural batch, could leave the user looking at empty canvas. When
  the batch adds, removes or moves a node other than a note, the tab on
  screen is fitted to the laid-out nodes and the notes bound to them, and a
  tab in the background forgets its pan and zoom, so the next visit fits its
  whole graph. A layout that moves nothing leaves the view alone, and the op
  shows no toast about unbound notes.
- **A second server on the same data refuses to start instead of damaging
  the running one** ([#529]). A server that finds another live one using
  the same user data directory or run database, on any port, now stops
  before it writes anything and logs one line naming that server's pid and
  address. A hand-run uvicorn and `cdui start -f` then exit with code 3,
  and a background `cdui start` exits 1 after printing the end of the
  server log. Because uvicorn runs the whole server startup before it binds
  the port, a second server used to rewrite `session.token`, after which
  `cdui run`, `cdui project` and `cdui plugin install`'s reload got 403
  from the running server until it was restarted, and to mark every
  running and queued run in the shared database `interrupted` for good.
  `cdui start` and `cdui dev` also check the address first, and exit 1
  without launching anything when another program holds it or a CodefyUI
  server already answers there. `cdui start -f` passes on the server's exit
  status instead of ending in a launcher traceback.
  `cdui start -- --workers N` is refused, and `WEB_CONCURRENCY` is dropped
  with a warning, because CodefyUI serves from one process. A server that
  crashed or was killed does not block the next start.

  **Breaking** for two servers run from one install, which the
  shared-instances page described as sharing one SQLite database: the
  second now refuses to start. Give each its own `CODEFYUI_USER_DATA_DIR`
  and `CODEFYUI_DB_PATH`.
- **An upload whose name Windows cannot store is refused on every server,
  and a custom nodes directory outside the install loads** ([#520],
  [#519]). An upload of a data file, image, model or custom node is now
  refused with a 400 that says what to change when its name holds
  `\ : < > " | ? *` or a control character, is a Windows device name such
  as `con.csv`, or is longer than 255 bytes of UTF-8; nothing on disk
  changes. Linux and macOS servers refuse these names too, so a project's
  files can always be moved to a Windows machine. On a Windows server they
  answered 500 or were stored as another file: `a:b.csv` and `x\b.csv`
  replaced `b.csv`, and `run 12:30.csv` disappeared into a hidden NTFS
  stream. Downloads and deletes stay looser, so a file already stored under
  such a name on Linux or macOS can still be reached: a lookup refuses a
  control character on every server and the other characters only on a
  Windows server, and a name too long for the volume answers 404 instead
  of 500. Export as Subgraph refuses the same names for a subgraph and says
  which character to take out, or that the name is too long. The Custom
  Node Manager shows the server's reason for a refused upload instead of
  "Upload failed: Bad Request", and a name starting with `__`, such as
  `__init__.py`, can no longer be uploaded, enabled or disabled there. With
  `CODEFYUI_CUSTOM_NODES_DIR` set outside the install, the nodes in that
  directory now load at startup, after an upload and on every reload; the
  manager listed them but the palette never had them, and a file named like
  one in `backend/app/custom_nodes` loaded the repository's copy instead.
  The setting is now documented.

  **Breaking** on a Linux or macOS server: an upload named like `what?.csv`
  or `run 12:30.csv`, which was stored before, now answers 400. Rename the
  file and upload it again.

### Fixed

- **The Auto Layout menu can be opened and used** ([#507]). The caret next
  to **Auto Layout** opened a menu that never showed: the split button
  clipped everything outside its border, and had since it was added, so the
  mode could not be changed and the main button kept running Layout
  Experiments, the default. The button no longer clips and looks the same.
  The menu is a menu of buttons now, so Tab reaches its items and Escape
  closes it, and **Layout Selected** is disabled while nothing is selected.
  It opens from the button's left edge, as File and Export do, and from its
  right edge when the left would carry it past the window. A half of the
  split button that has keyboard focus now shows its whole focus ring.
- **Every toolbar menu closes when you press the canvas** ([#507]). File,
  Export, Auto Layout, the plugin "..." menu, the font size menu and
  Settings closed on a press outside them, except on the canvas, which stops
  the press before it reaches the rest of the page. They now hear the press
  before the canvas can stop it.
- **A node dropped on the empty tab's gallery lands on the canvas, and
  Delete works after a shifted key** ([#526], [#501], [#506] item 3). On an
  empty tab, a node, preset or example dropped on the example gallery is
  now added where it was dropped, as on the canvas; the gallery showed a
  no-drop cursor, and only the margin around it took a drop. After `?`,
  Shift+L, Ctrl+Shift+Z or any shifted key whose Shift came up first, the
  first Delete did nothing, because React Flow's Delete binding kept a
  stale key. The canvas and the Model Architecture editor now handle Delete
  themselves, under the same rules: nothing while you type in a field or
  while a panel is open, and Backspace still does nothing. A Shift+press or
  Shift+drag on the empty canvas no longer highlights text in the sidebar
  and the tab bar, so Ctrl+C and Ctrl+V after a box selection copy and
  paste the nodes instead of that text, and the press takes focus out of a
  field such as the palette search, as a plain press does.
- **A long LLMChat answer keeps moving on its card without filling the run
  database** ([#523], [#525]). LLMChat stored one progress event per
  streamed chunk, each holding the whole answer so far: 12.6 MB for a
  16,000-character answer and 35.5 MB for 8,000 Chinese characters. Past
  the event cap, about 131,000 English or 22,000 Chinese characters, the
  card stayed on old text until the node finished. Its frames now come at
  most twice a second and carry only the answer's last 1,000 characters,
  which is all the card shows, and the last frame is the end of the answer,
  also after Stop. The node's `text` output is still the whole answer.
  TextGenerate and HFTextGenerate send the same tail. A custom node that
  streams text should do the same with `progress_text_tail` and
  `ProgressThrottle` from `app.core.loop_control`, as the custom-nodes page
  now says. In the zh-TW interface a running card's captions are in
  Chinese: epoch and loss on TrainingLoop and DiffusionTrainingLoop, in the
  Results panel's words, and the embedding count on TextEmbedding and
  WordVector. The zh-TW Training tab uses the same word for epoch. A custom
  node's progress text still shows as the node sends it.
- **A key typed into an LLMChat key field reaches the run** ([#537]). From
  1.4.0 on, **Run** sent the graph with every SECRET field blanked, so a key
  typed into `openai_api_key` or `anthropic_api_key` never reached the run.
  With no environment key the run failed with the missing-key error while
  the field still showed its dots; with `CODEFYUI_OPENAI_API_KEY` or
  `OPENAI_API_KEY` (or the Anthropic pair) set on the server, the run used
  and billed the server's key instead of the typed one, and nothing on
  screen said so. Run now sends the typed key to this server with the run.
  That includes a key typed into a node inside a block, or into an older
  preset that still shows its key field. Save, every export, autosave and
  the plugin API still get `""`, and the run history still stores the
  field blank. When the server does not recognise a node's type, such as a
  custom node disabled from another browser, it now stores every setting
  of that node blank in the run history, because it cannot tell which of
  them is a key. When Run finds the connection closed, the browser console
  prints only the action's name, no longer the whole message, which can
  now hold a key.

  **Breaking** for a graph that keeps a key in an LLMChat key field: that
  key now wins over the server's environment key, as the docs describe, so
  a wrong or old key left there fails with the provider's authentication
  error where the run used to succeed on the server's key. Clear the field
  to use the environment key.
- **A key in a node inside a block stays blank on Save and every export
  after its type leaves the node list** ([#537]). Save, Export JSON, Export
  Python, workspace export, autosave and the plugin API blanked a SECRET
  field inside a block only while the node list still had the node's type,
  or the preset list the preset's name. After a custom node was disabled in
  the Custom Nodes manager, or a fetch dropped a preset that an opened file
  had brought, they wrote the typed key out, and the server's save check
  could not catch it either. The editor now remembers every field that was
  SECRET until the page is closed, and blanks it.
- **A zh-TW page declares Chinese, the Custom Node Manager keeps keyboard
  focus, and a running tab says it is running** ([#504], [#490] item 4,
  [#506] item 2). In Traditional Chinese the page now declares
  `lang="zh-TW"`, so a screen reader reads it with a Chinese voice instead
  of English pronunciation, also after the language menu or a workspace
  import changes the language. In the Custom Node Manager, focus stays on
  **Enabled** or **Disabled** after a press, so a second press undoes it,
  and after **Delete** it moves to the next file's Delete, the previous
  file's, or **Upload .py**; the list no longer blanks to "Loading..."
  after every action. A tab's accessible name ends in "running" while it
  runs, where a run in a background tab was only a yellow dot. Closing the
  Package Center or the Plugin Center opened from **Settings** returns
  focus to the Settings button, as Escape or **Create segment** closing the
  Settings popover now does, and Escape with its **Reset** confirm open
  closes only the confirm. Two overlapping reads of the custom-node list
  can no longer end on the older one, in the manager or in the sidebar's
  **Custom & Plugins** tab, which also keeps its load error on screen
  during a re-read. The manager's **Enabled** and **Delete** labels and the
  Runs panel's **Delete** were under the 4.5:1 contrast WCAG AA asks for on
  a hovered row; they use text colours now, and green and red stay on the
  border.
- **A failed token fetch no longer leaves saving broken until a reload**
  ([#482]). When the request that fetches the session token failed outright,
  for example while the server was restarting, or came back unreadable, the
  editor kept the failure, and every later save, run or plugin switch could
  fail with "Failed to fetch" until the page was reloaded. The next request
  now fetches the token again. A fetch still in flight when the token is
  dropped can no longer put the old token back, and a 403 on a request that
  cannot be sent twice now drops the token too, so the next request gets a
  fresh one.
- **A setting changed in a placed preset's Configure window shows in the
  graph summary** ([#429]). The summary above a git diff read only a node's
  own parameters. A preset keeps its settings per inner node, in
  `data.internalParams`, so changing Epochs on Training Pipeline and saving
  gave no summary line at all, only the patch. Each changed setting is now a
  line under the preset node, such as
  `train-pipeline: train_loop.epochs 5 -> 10`, with the same clipping and
  eight-line budget as any other parameter.
- **LogisticRegression and SVMClassifier stop passing arguments
  scikit-learn is removing** ([#524]). LogisticRegression's `penalty`
  argument goes away in scikit-learn 1.10, expected around December 2026
  for Python 3.12 and later, and LogisticRegression on scikit-learn 1.8
  and SVMClassifier on 1.9 printed a FutureWarning on every run. From 1.8,
  LogisticRegression now passes each option the way scikit-learn's
  deprecation message prescribes (`l1_ratio=0.0` for l2, `l1_ratio=1.0`
  for l1, `C=inf` for none), and `penalty` as before on older versions, so
  l2, l1 and none fit the same model from scikit-learn 1.3 up.
  SVMClassifier no longer passes `probability=False`, its default. Saved
  graphs are unaffected: the `penalty` parameter and its three options are
  unchanged. LogisticRegression now refuses, with its own message, a
  `penalty` other than l2, l1 or none and a `C` that is not above 0, which
  scikit-learn used to refuse itself. Its `penalty` hint names the solvers
  it uses: saga for l1, lbfgs for l2 and none.
- **`cdui run` prints each node's progress** ([#531]). The progress lines
  had never printed since the command was added: it read the numbers from
  the top level of an event, one level above where the server puts them,
  and its tests built their events in the same wrong shape. Each progress
  update now prints one line, counters first and then measurements, such
  as `epoch 1`, `batch 69/938` and `loss=0.4539`; a training loop prints at
  most two batch lines a second and one line per epoch. A count prints with
  its total (`tokens 12/256`, `episode 3/10`), a validation batch reads
  `val batch 5/40`, an embedding update prints `embedding 96/320` as its
  card does, and a whole number prints in full instead of as `1.235e+06`.
- **`cdui packs remove` prints an uninstall line that works in any shell,
  and Ctrl+C ends a Windows command with exit code 130** ([#503], [#488]).
  The `uv pip uninstall` line that `cdui packs remove` ends with now quotes
  the interpreter path, as the plugin uninstall line already did. Unquoted,
  Git Bash stripped the path's backslashes, and a space in the path, which
  a user folder can have, split it in every shell. On Windows, Ctrl+C in a
  `cdui` command that runs in the backend environment, such as `cdui run`,
  `cdui packs`, `cdui start -f` or `cdui dev`, now ends with that command's
  own exit code, 130 when Ctrl+C killed it outright, as the help text
  documents; the launcher used to add a KeyboardInterrupt traceback of its
  own and exit 0xC000013A, which a script reads as a crash. A command that
  crashes exits with its own status, such as 0xC0000005, instead of
  0xFFFFFFFF. Converting the GloVe word-vector table no longer fails when
  an antivirus scanner, an indexer or a backup tool briefly holds the old
  table open: the final move is retried for up to a second.
- **Nodes that share a sentence model no longer crash or borrow each other's
  token cap** ([#485]). Every node and every run in the server process that
  uses the same sentence model on the same device shares one loaded model,
  and its token cap is a setting on it. A cap of 0, documented as the
  model's own default, meant whatever the previous node had set: in the
  RAG-Local-Offline example, setting one node's cap to 64 made the other
  embed every passage at 64 tokens instead of 512, and WordVector on a
  sentence model always took the last cap. Two encodes at once, from two
  runs on a shared server or two nodes on one level of an unseeded run,
  could embed at the other's cap or crash with
  `RuntimeError: Already borrowed`. Each loaded model now has its own lock,
  held for one batch at a time with that batch's cap, and 0 means the cap
  the model shipped with. Stop still works while a node waits for another
  node's batch.
- **A NUL in a file name is refused, not answered with a 500** ([#483]).
  Fourteen requests to the data-file, image, model, custom-node, media and
  example routes answered a NUL in a name with a 500 and a traceback in the
  server log, and five of them are GETs that need no token; the custom-node
  toggle did the same for a `filename` that is not a string. The eight path
  checks those routes spelled out are now one, `resolve_under` in
  `app/core/data_paths.py`, and each route gives the answer it already gave
  for a name it refuses. It refuses a NUL itself, because on Windows with
  Python 3.13 or later `Path.resolve()` accepts one.
- **A sweep cancel counts only the runs that finished** ([#483]).
  `POST /api/sweeps/{id}/cancel` counted a variant as `already_finished`
  when its run still said `running` but no cancel could reach it: a run
  driven by another server process using the same database, a row whose last
  write failed, or a run this process was finishing at that moment. Such a
  variant is in neither count now, like one that never got a run, so
  `cancelled + already_finished` is no longer always the number of variants
  that had a run. The harvest also gives no objective for an empty metric
  name, as retention already did.
- **A plugin fresh from `cdui plugin new` installs, and a refused file gets
  advice that works** ([#413], [#461]). The scaffold's test setup faked the
  `cdui_plugins.<id>` package with `import sys`, which the install scan
  refuses, so a new plugin could not be installed from its own repository.
  It now ships a `pytest.ini` that puts the plugin root on the import path,
  and its test imports `from nodes.example_node import ExampleNode`. With
  `--ui`, the example node's custom body registers under the node's real
  type, hyphens kept (`my-plugin:Example`), so it mounts whatever the id.
  When the scan refuses a file, the message names its path in the plugin
  and the line. For a file outside `nodes/` it says why the file was read,
  suggests changing the file rather than declaring a grant, and links the
  new "Tests are scanned too" section of the plugin docs, which also shows
  how to move an older scaffold's tests over. It suggests a `[security]`
  grant only when some grant would let the file through, so a test file is
  no longer told to ask for `--trust-author`. For maintainers,
  `scripts/sync_plugin_sdk.py --template <checkout>` checks the SDK copy in
  a checkout of the template repository and brings it in step; that copy
  had fallen three API versions behind, and [CodefyUI-Plugin-Official#5]
  brought it to apiVersion 5.
- **A graph that `workspace.openGraphs` refuses for the tab limit leaves the
  palette as it was** ([#416]). The call read each entry before it checked
  the 32-tab limit, and reading merges the presets a graph carries into the
  Nodes palette, so an entry refused with `too_many_tabs` left presets from a
  graph that never opened, until the page was reloaded. The limit is checked
  first now. An entry that is both unreadable and over the limit answers
  `too_many_tabs` instead of `invalid_graph`.

### Internal

- **A half-promoted CHANGELOG fails the release PR, and a tag it does not
  name or date fails Release Build** ([#462]). Step 1 of
  `.github/RELEASING.md` was checked by nothing, and 2.8.2 shipped dated a
  day before its tag. `scripts/check_changelog.py` runs on every PR through
  `backend/tests/test_check_changelog.py`: `## [Unreleased]` first, below it
  the newest version named after `backend/pyproject.toml` and dated no
  earlier than the one below it, the versions newest first, and one compare
  link per version. On a tag push, Release Build also requires the tag to be
  the newest version, its heading to carry the tag's UTC date and
  `[Unreleased]` to hold no entries, before any draft release is made; run
  `python scripts/check_changelog.py --tag X.Y.Z` before `git push` to find
  out first. An ordinary PR that adds entries under `[Unreleased]` passes.
- **Every pull request builds the docs site, CONTRIBUTING.md says how open
  issues are ordered, and the Architecture page covers the frontend**
  ([#399] gap 1, [#246], [#141]). A new workflow, `docs-build.yml`, builds
  the docs in both languages on every pull request, so a broken link,
  anchor or MDX page fails the check `docusaurus build (en + zh-TW)` before
  the merge, instead of failing Docs Deploy after it and leaving the site
  on its last good version. It has no path filter, so it can be made a
  required check. CONTRIBUTING.md now says how open issues are ordered: a
  wrong result that looks right first, then a visible failure, then safety
  nets, then polish, and a defect that only bites on a shared server is
  not ranked lower for being rare on one laptop. It also says that review
  follow-ups are filed by area as numbered items and folded into the next
  PR that touches their file. The Architecture page, in both languages,
  follows an edit on the canvas to a run and the run's events back to the
  canvas, and a plugin from install to the editor. The `--dev` extra's
  package list in the README, the installation page and the line
  `cdui install --dev` prints now names all five packages.
- **Backend tests no longer overwrite the real session token, and a
  frontend test that adds act() warnings fails CI** ([#538], part of
  [#505]). Three test files start the real app, and every backend test run
  overwrote the session token that `cdui` commands use to reach a running
  `cdui start`, which then answered them with 403 until it was restarted.
  The test session now uses its own temporary user-data directory, so no
  test writes the real token, plugin lockfile, pack cache or Codex login,
  and a run deletes its temporary directories when it ends, also after
  `--collect-only` or Ctrl+C. `pnpm test` counts React act() warnings per
  test file and fails when a file has more than
  `frontend/scripts/act-warnings.baseline.json` allows, naming each test
  that warns; the baseline is 1,132 warnings in 39 files, and
  `pnpm test:act-baseline` lowers it after a clean-up and never raises it.
  A test compares `THIRD_PARTY_NOTICES.md` with `frontend/package.json`
  and `backend/pyproject.toml`, and the palette-summary check for
  first-party packs reads three shapes of node file it used to miss and
  checks the zh-TW catalogue against the packs. Clearing the existing act()
  warnings is still open in [#505].

## [2.8.5] — 2026-09-22

The keyboard reaches the workspace tab strip, and no longer the canvas
behind an open panel. The strip could only be used with a mouse; now the
Tab key reaches it, the arrow keys move between tabs, Enter switches, F2
renames and Delete closes, and a screen reader announces each tab. With the
Package Center, the Plugin Center, the template gallery, a git diff or the
Custom Node Manager open, Delete removed the selected nodes on the canvas
behind it and Shift+L re-laid out the graph; neither does now.

`cdui plugin uninstall` now names the Python packages it leaves behind, as
the Plugin Center already did, and both offer to remove only packages
nothing else needs, never one CodefyUI itself depends on. The release
download, `frontend-dist.tar.gz`, now carries `COMMERCIAL-LICENSE.md` and
`CONTRIBUTING.md`, which its license notices point to, and a release build
refuses an archive that lacks them.

The documentation was checked against the code and brought up to 2.8.4, in
English and in Traditional Chinese. It covers what shipped since 2.7.0 — the
Welcome screen, the device messages, the inspector's running state,
workspace files — and every HTTP route the server has. Every screenshot was
taken again from the current app.

Four more faults that could lose or damage what a user had are gone: two
plugin writers overwriting each other's record of what is installed, a
preset name escaping the presets folder, a sweep discarding its own results
without saying so, and a plugin write that changed nothing emptying the
redo history. `cdui plugin new` also scaffolds an example node whose
summary fits the palette, and the first-party packs' nodes are held to the
same one-line summary as the built-ins.

### Changed

- **The documentation matches 2.8.4** (#474). New sections cover closing the
  last tab and the Welcome screen; the device select and what it says when a
  device is not available
  ([GPU & device](https://docs.codefyui.com/getting-started/gpu-device#when-a-device-is-unavailable));
  TrainingLoop's options and the metric series it records; the graph file's
  `settings` object; the rule that turns a graph's title into its address;
  and Basic node-category mode, node cards, notifications and the Execution
  Log. The [API reference](https://docs.codefyui.com/advanced/api-reference)
  lists all 131 routes, including the 32 `/api/git` routes. The Your First
  Graph walkthrough runs with default parameters again, and the plugin
  API's minimal example uses a node type and handles that exist.
- **Switching the docs language keeps your place** (#474). Every zh-TW
  heading carries its English twin's anchor, the search box and search page
  are in Traditional Chinese, and a link to a missing anchor now fails the
  docs build.
- **The MNIST examples no longer say they download MNIST** (#474). It ships
  with CodefyUI; only inside a project directory does the first run
  download it.
- **NOTICE and the licensing page say the Python dependencies are installed
  from PyPI, not redistributed** (#474). The licensing page names the two
  MPL-2.0 packages among them, certifi and tqdm.
- **The screenshots show the current app** (#460). The README, the docs home
  page in both languages and the preview image of a shared docs link showed
  the app as it was in May or earlier: bezier wires, no Save button, no
  sidebar rail, no close button on the tab. They were captured again, in
  English and in Traditional Chinese, and the link preview is now a 1200x630 card instead of the whole 3834x1896
  window.

### Fixed

- **The tab strip works from the keyboard** (#402). The Tab key stops once
  on the strip, at the active tab; Left and Right move between tabs,
  wrapping at the ends, and Home and End go to the first and the last. Enter
  or Space switches to the focused tab, F2 renames it, and Delete closes it
  as its close button does, so a tab holding a graph still asks first. The
  arrows move focus without switching, because a switch redraws the whole
  canvas. A screen reader is told that the strip is a set of tabs, which one
  is selected, and which plugin opened a tab and whether it is read-only.
  Double-clicking a word in the rename box no longer throws away what you
  had typed.
- **A modal now takes the keyboard with it** (#475, #484, #491). With the
  Package Center, the Plugin Center, the template gallery, a git diff or the
  Custom Node Manager open, pressing Delete deleted the selected nodes on the
  canvas behind it, and Shift+L silently re-laid out the graph. Eight
  shortcuts were reaching past an open panel; they stop at it now, and the
  layers editor still deletes its own layers, because it excludes itself.
  The Custom Node Manager also takes keyboard focus while it is open and
  gives it back afterwards, and Esc closes it.
- **`cdui plugin uninstall` names the Python packages it leaves installed**
  (#414). Like the Plugin Center, it prints a sentence naming them and then
  the `uv pip uninstall` command that removes them, on a line of its own.
  Both now leave out any package that CodefyUI or another installed package
  depends on, that another plugin declares, or that a Package Center pack
  installs. The Plugin Center's list used to be everything the plugin
  declared, so a plugin that declared `numpy` came with a command that would
  have removed it from under CodefyUI. The interpreter path in the command
  is quoted now; unquoted, Git Bash dropped its backslashes and a path with
  a space split in two.
- **The release download carries the license files its notices point to**
  (#459). `NOTICE` and `THIRD_PARTY_NOTICES.md` in `frontend-dist.tar.gz`
  point to `COMMERCIAL-LICENSE.md`, which the archive did not contain, and
  `NOTICE` and `COMMERCIAL-LICENSE.md` point to `CONTRIBUTING.md` for the
  contributor terms the commercial license rests on. Both files ship now,
  and a release build refuses to attach an archive that is missing any of
  the five: these two, `LICENSE`, `NOTICE` and `THIRD_PARTY_NOTICES.md`. An
  installed CodefyUI was never short of them, since both installers clone
  the whole repository.
- **Two writers can no longer erase each other's plugin installs** (#412).
  `installed.json` was read and written by seven places in the CLI and the
  server with no lock between them, so an install, an uninstall or an enable
  could vanish — including from a check for updates that found nothing to
  do. Every writer now edits it under one lock, and a caller that cannot
  have the lock is told so rather than left to overwrite.
- **A preset name cannot escape the presets folder** (#476).
  `Export as Subgraph` turned the name straight into a filename without
  rejecting backslashes or drive letters, so on Windows a name carrying path
  syntax wrote the file outside the presets directory. Names are now checked
  before they become a path and the result is verified to be inside it, and
  a refused name says which rule it broke instead of showing
  `[object Object]`.
- **A sweep that loses its results says so** (#404). When retention could
  not copy a sweep's objectives across before deleting its children, the
  numbers were gone with nothing recorded; the sweep row now carries the
  reason. `cancelling` is documented for what it is: every running child was
  asked to stop, not a promise that any of them will — read the outstanding
  count, not the clock.
- **A plugin write that changes nothing no longer costs an undo step or your
  redo history** (#494, part of #397). A batch that left the graph as it
  was, such as a node moved to where it already stood or a note given the
  text it already had, still pushed an undo step, and pushing one empties
  the redo stack: a plugin that wrote the same state over and over erased
  your redo history and left a Ctrl+Z that did nothing. Such a batch now
  commits nothing and answers `committed: false` with an unchanged
  `revision`, so for a plugin author `committed: false` can now also mean
  that nothing changed.
- **`cdui plugin new` scaffolds an example node whose summary fits the
  palette** (#496, part of #461). Its `DESCRIPTION` was 70 characters, past
  the 56 every shipped node keeps to, so the palette cut it off, and it had
  no `DETAILS`. The summary is 35 characters now, and a `DETAILS` shows what
  the field is for: the summary is the one line the palette row shows,
  `DETAILS` the longer text the config panel and the Docs tab show.

### Internal

- **A first-party pack node can no longer grow its palette summary back into
  a paragraph** (#463). The test that holds a node's summary to one line of
  at most 56 characters, with no Chinese in it, covered only the built-in
  nodes; it now also covers the 28 nodes of the `deep`, `edu`,
  `foundations`, `rl` and `stats` packs. It reads the pack files rather than
  the node registry, so a plugin installed from outside the repository is
  still never checked, and a pack node has to set its `DESCRIPTION` as a
  plain string in its own class.

## [2.8.4] — 2026-09-20

Every example title in the gallery fits on its card.

All 38 of them were ellipsized — measured, not estimated, on a 2560px window.
The root font-size is `clamp(16px, 0.35vw + 11px, 19px)`, so the type grows to
19px on a wide screen while the card stayed pinned at a literal 200px: the
title had the least room exactly where the screen had the most. Cards are now
`13rem` and scale with the type, the title wraps to two lines instead of being
cut at one, and the description sits a step below it rather than at the same
weight. The detail pane and the search box were px for the same reason and are
rem now too; the empty-canvas card and the sidebar's Templates row got the
same treatment, since all three print the same name.

The names themselves were the other half. Nothing had ever capped them, and
they had reached eleven words and 58 columns; a description could be 56. A
name is now a label — one line, at most five words and 34 columns — and a
description is one line of at most 40 columns, which is twenty Chinese
characters. 57 of the 72 names and all 72 descriptions were rewritten to fit,
in English and in Traditional Chinese. Both caps are pinned by tests over both
roots, and a new one refuses two examples that ship the same name — it is the
one label the gallery card, the sidebar row and the empty-canvas card all
print.

And the line under the title now says what the graph does. It had filled up
with logistics and scores — *About 99% accuracy; needs a download*, *Needs rag
+ sentence-embeddings packs*, *0.97 success; needs a GPU and an hour* — which
is the card spending the one line it has on everything except the example. It
reads *Each block learns only a correction* and *Every dataset stage is its own
node* now. What an example needs before it will run is written in the note on
its canvas, in both languages, beside the nodes it is about, and listed in the
docs; the tests that used to require a requirement on the card now require it
in a note and refuse it on the card.

Away from the gallery, two things that disagreed with the screen in front of
you. The workspace always held at least one tab, so a tab you were finished
with could be emptied but never put away; the last one closes now, onto a
welcome screen that a reload comes back to. And the compute device is saved in
the browser, so a `cuda` chosen on a machine that has a GPU follows you to a
server that has none — the toolbar and Settings each said something different
about it, and neither could be put right from the screen. Both now say the run
will fall back to CPU, and picking a device the server does have takes effect.

### Changed

- **The last tab can be closed, and closing it lands on a welcome screen.** The
  close × was hidden on the only remaining tab and `removeTab` refused to act
  on it, so a tab you were finished with could be emptied but never put away —
  the workspace always held at least one. It is closable now, and a workspace
  with no tab open shows a welcome screen instead of an editor with nothing to
  edit: a short greeting and "New blank graph" on the left, the example gallery
  on the right. The state is saved like any other, so a reload comes back to
  the welcome screen rather than to a tab nobody asked for.

  What goes with it: the toolbar swaps for one carrying only what belongs to
  the app rather than to a graph (Settings, Help, font size, language — the
  language button especially, since this is the first screen a new install
  shows), Settings drops its Recording and Training sections while no graph is
  open, and the gallery modal offers only "Open in new tab" there, because
  Insert has no graph to merge into.

- **The example gallery is wider, and a card's node count no longer wraps.**
  The empty-canvas gallery was capped at 900px, which on a wide monitor left a
  narrow column of three cards per row down the middle of the screen; it now
  goes to 1100px, where the same cards sit five or more to a row. Separately,
  inside a card a long category chip and the node count no longer compete for
  one line: the count stays whole on the first line and the chip is the part
  that gets an ellipsis.

### Fixed

- **A plugin panel no longer throws when the last tab closes.** `getGraph()`
  read the active tab without checking there was one, so a panel that reads the
  graph on mount — the self-learning pack's does — hit a `TypeError` inside its
  own render as soon as the workspace was emptied. It answers with an empty
  graph now, which is what the screen is showing.

- **The toolbar and Settings no longer disagree about which device a run will
  use.** The compute device is saved in the browser, so a `cuda` set on one
  machine follows you to a server that has no GPU — and nothing reconciled the
  two. The toolbar offered "Follow Settings (cuda)" while the Settings select
  showed CPU, every run was submitted as `cuda` and quietly downgraded to CPU
  by the server, and the setting could not be put right from the screen:
  choosing CPU fired nothing, because CPU was already what the select
  displayed. Both surfaces now mark such a device as not on this server, the
  Settings row says runs fall back to CPU, and picking a device the server does
  have takes effect. That row also names a GPU the server is not using —
  installed, but running the CPU build of PyTorch — and prints the command that
  installs the right one.

## [2.8.3] — 2026-09-20

The 72 examples say what they are for, explain themselves on the canvas and end
on a number — and the tabs you have open now travel in one file.

The gallery was 35 built-in examples in four groups, one of which — "Advanced
Examples" — held 17 of them, and a card's description ran to as much as 1,272
columns in a row that can show 56. Examples are now grouped by what they are
for, every description is one line that fits, and the explanation that used to
be crushed into that field sits on the canvas as a note beside the nodes it is
about: 197 of them, each written in English and then in Traditional Chinese.
Three built-in trainers and two teaching-pack trainers gained an evaluation
tail, so a training run ends on an accuracy measured on images the loop never
saw, and a new example trains a CNN on a HuggingFace dataset with every stage
on the canvas instead of inside a preset.

Reading all 72 closely turned up graphs that did not do what they said.
*Inference CNN on MNIST* fed the model images normalised differently from the
ones it trained on; *Forward Diffusion* blended noise into noise; three graphs
computed the number they exist to demonstrate and never showed it; and eight
teaching-pack descriptions quoted accuracies their graphs do not produce. Every
figure a description or a note quotes is now one that was read off a run of the
file as shipped, and a test pins it to the port it came from.

The rest of the release is three things that could go wrong away from the
gallery. Open tabs lived only in one browser's IndexedDB, and now export to a
single `.cduiworkspace` that imports beside the tabs already open. A node
clicked while the graph was running said its run data had expired, rather than
that it was running, and stayed that way after it finished. And a graph with a
note on it ran in the editor but failed at `python run_graph.py` with `Unknown
node type: note` — notes are dropped before validation now, so every caller
sees what the canvas always did.

### Added

- **Every open tab in one file.** Open tabs live in the browser's IndexedDB,
  so moving to another browser or another computer lost them, and the only
  export was one graph at a time. **Export → Workspace (.cduiworkspace)**
  writes every editable tab that holds a graph to one
  `workspace-YYYY-MM-DD.cduiworkspace` — its title, its graph and its run
  settings, and which tab was active — plus six preferences: Language, Font
  size, Connection style, Grid snap, Show node tooltips and Node category
  mode. **Import...** in the Graphs tab adds those tabs beside the ones
  already open and replaces no open graph; a browser holding one empty tab
  ends up with exactly the exported set.

  Secret parameter values, anything a plugin stored in the browser, run
  results and trained weights, saved-graph bindings, the Settings compute
  device and the panel layout are never written. An imported tab therefore
  arrives bound to no saved graph: its first Save asks for a name, and a name
  already in the list is confirmed before it is replaced. Each imported tab
  gets a graph id of its own, so two copies of one graph never share trained
  weights on the server. Secrets are recognised from the node's definition,
  so a node whose type the exporting browser has not loaded has none to
  recognise — the limit Save and Export as JSON already have.

  An entry that cannot open — not a graph, or past the 32 tabs an import
  stops at — is skipped without sinking the rest, and leaves none of its
  presets behind in the palette. A file over 64 MiB, or a workspace file
  written by a newer CodefyUI, is refused whole. A node type this install
  does not have opens as a placeholder and a warning names it; installing the
  plugin afterwards does not re-link it, so import the file again. See
  `docs/docs/usage/tabs-persistence.md`.

- **An example says where it belongs in the gallery.** A `graph.json` may
  carry a top-level `gallery` block — `{"section": "architectures",
  "family": "CNN", "order": 2}` — and `GET /api/examples/list` serves
  `section`, `family` and `order` with every example it lists. `section` is
  one of `quickstart`, `training`, `llm`, `concepts` and `architectures`;
  `family` is the sub-heading inside **Model Architectures**; `order` sorts
  within the group, and an example without one comes after those that have
  one. A field the list cannot read — an unknown section, an `order` that
  is not an integer — is served as nothing for that field alone, so a
  third-party pack with a typo in its metadata loses a heading instead of
  taking the gallery down with it. All 36 built-in examples declare a
  block. See `docs/docs/usage/examples-gallery.md`.

- **Every built-in example explains itself on the canvas.** Each of the 36
  carries an overview note beside its `Start` node — what the example
  demonstrates, what to look at after a run, what it needs and roughly how
  long it takes — and up to four stage notes on the nodes that are the idea:
  the `Add` that closes a residual block, the `Permute` that reshapes a
  tensor for attention, the three dataset nodes to change for your own data.
  Each note is written twice inside the one note, an English paragraph then
  the same thing in Traditional Chinese, so it reads in both languages with
  no translation table to keep in step. Notes are what the long descriptions
  became: the explanation now sits beside the nodes it is about instead of
  in a field that cuts at the edge of a card.

- **A training example built entirely from HuggingFace datasets.** *Train a
  CNN on a HuggingFace dataset* wires `AI-Lab-Makerere/beans` — 1,295 photos
  of bean leaves in three classes — through three `HuggingFaceDataset` nodes,
  one per split, with no `Training Pipeline` preset hiding a stage: every
  node your own data passes through is on the canvas and can be opened. Its
  notes name exactly what to change for another repo — `dataset_name`,
  `subset`, `image_column`, `label_column`, the split names and the slice
  syntax for a repo that ships no validation split, and `out_features` for
  the number of classes — and the two limits: image classification only, and
  labels that are already integers. Four CPU runs of the shipped file
  measured 0.82 to 0.85 test accuracy against a 0.33 chance baseline, about
  two minutes each.

- **The training examples score what they train.** *Train CNN on MNIST*,
  *Train a Transformer classifier on MNIST* and *Train ResNet on CIFAR10*
  each gained a second `Dataset` on the test split, an `EvaluateModel` and a
  `Print`, so a run ends on a number measured on images the training loop
  never saw — about 0.99, 0.96 and 0.63 respectively on the shipped epoch
  counts. *Train CNN on MNIST* also tiles 16 test images beside the 16
  digits it predicted for them, so the accuracy can be checked by eye.

- **The teaching packs' examples explain themselves on the canvas too.** All
  36 examples the `foundations`, `deep`, `rl` and `stats` packs ship now
  carry the same notes the built-ins do: an overview note beside the `Start`
  node and stage notes on the nodes that are the idea — the
  `Concat` where a U-Net's skip doubles the channel count, the `Add` that
  closes a residual, the one parameter that is the whole lesson. 94 notes in
  all, each written twice inside the one note, English then Traditional
  Chinese. Where a graph does less than its chapter promises, the note says
  so rather than describing the version the reader does not have: the GRPO
  example stops at the group mean and names `GroupRelativeAdvantage` as the
  node that does the subtraction, and the untrained attention and reward
  examples say their numbers come from a seed rather than from training.

- **The two teaching-pack MNIST trainers score what they train.** *C3-1
  Train LeNet-style CNN on MNIST* and *C2-5 Train a 784→128→64→10 MLP on
  MNIST* each gained the same evaluation tail the built-in trainers now
  have — a second `Dataset` on the test split, an `EvaluateModel` fed from
  the pipeline's `model` output, and a `Print` — so a lab ends on a number
  measured on the 10,000 images the loop never saw. Measured on CPU at the
  shipped five epochs: 0.9876 for the CNN, 0.9694 for the MLP. Each
  evaluation follows its own graph's training device, which both pin to
  `cpu`.

### Changed

- **The example gallery is grouped by what an example is for.** Seven
  sections — Quick Start, Training, LLM and RAG, Concepts, Model
  Architectures (sub-grouped by CNN, RNN, Transformer, Diffusion and RL),
  Plugin Packs and Other — in place of Quick Start, Advanced Examples,
  Plugin Examples and Model Architectures, where "Advanced Examples" meant
  everything that was not one of the three starters or one of the 15
  architecture walkthroughs: 17 of the 35 built-in examples in one list.

  The three surfaces that list examples now share one grouping. The
  empty-canvas overlay pinned three examples by path and ranked the rest
  through a hard-coded category order; the sidebar's Templates tab and the
  Template Gallery grouped by the folder on disk instead. Folders do not
  move — a section is declared in the graph file — so the paths in the
  docs, in the translation tables and in `run_graph.py` arguments are
  unchanged.

  An example description is now a single line of at most 56 columns, the
  width the card, the sidebar row and the detail pane can show without
  cutting; the longer explanation belongs in a note on the canvas, beside
  the nodes it is about. All 72 descriptions obey it, in English and in
  Traditional Chinese — the longest ran to 1,272 columns — and each one
  that needs a GPU, a download, a pack or a running service says so in the
  line itself. Nothing is exempt: the rule holds over every example in
  `examples/` and every example a pack ships, with no allowlist on either
  side.

- **Seven examples were renamed to say what they are.** *Api-Function* is
  **Call a graph as an API**; *Train Mini-GPT on MNIST* is **Train a
  Transformer classifier on MNIST**, which is what it is — a Transformer
  used as an image classifier, not a language model. *Iris with sklearn KNN:
  same graph, production scale* and *Mini U-Net (Compact): the same
  architecture in one node* both pointed at a sibling the base install does
  not have, and are now **Classify Iris with k-nearest neighbours** and
  **Mini U-Net as a single node**. *RNN One Step* unrolls three steps, so it
  is **RNN unrolled: three steps, one set of weights**; *Mixture of Experts:
  top-k routing in 5 nodes* has six, so the count is gone; and *Forward
  Diffusion: gradually adding noise* is now **a digit dissolving into
  noise**, which is what it shows. Folder paths do not move, so the docs,
  the translation tables and `run_graph.py` arguments are unchanged.

- **Thirteen teaching-pack examples were renamed for the same reason.** Each
  keeps the lesson code it had, which is how the textbook refers to it, and
  drops a promise the graph does not keep or a chain of arrows the canvas
  already shows. *C4-2 Attention finds 'it → cat'* is **C4-2 Self-attention
  over a tokenised sentence**: its sentence is Chinese, and `cl100k_base`
  splits those 14 characters into 25 tokens, most of them byte fragments, so
  no row is labelled `it` and none ever was.
  *C5-4 GRPO: group-relative advantage replaces the value-network baseline*
  is **C5-4 GRPO: the baseline is a group mean, not a critic**, because the
  graph computes the mean and stops there. *Multi-Head Causal Attention:
  GPT-style decoder block* is **two heads, one mask** — it has neither the
  `LayerNorm`s nor the residual adds a decoder block needs, which is what
  the C4-3 example is for. Folder paths are unchanged.

- **The Graphs tab's import button reads "Import..."** and takes a graph
  `.json` or a `.cduiworkspace`, told apart by what is inside the file rather
  than by its name. Importing a single graph still replaces the current tab's
  canvas; importing a workspace only adds tabs.

### Fixed

- **Inference CNN on MNIST fed the model images unlike the ones it trained
  on.** `Dataset` normalises every MNIST image with mean and standard
  deviation 0.5, so the training graph saw values in `[-1, 1]`; this graph
  handed `ImageReader`'s `[0, 1]` tensor straight to `Inference`. The logits
  were therefore not the ones the saved weights were trained to produce.
  The graph now applies the same shift and scale before the model, and
  prints the digit it read alongside the logits and the probabilities.

- **Numbers that were computed and never shown.** The *ResNet-18 / CIFAR-10
  baseline* ran `EvaluateModel` and left its `accuracy` port unwired, so the
  95% the example exists to demonstrate never reached the screen; it also
  evaluated on a hard-coded `cuda` while training followed the run's device.
  *Train a VLA on PushWorld* computed a closed-loop success rate, an average
  episode length, a rollout report and a held-out action MSE, and showed
  none of them. *Classify Iris with k-nearest neighbours* fit a classifier
  and never scored it. Each now ends on a `Print` or a `GraphOutput`, and
  the ResNet-18 evaluation follows the run's device like its training does.

- **Forward Diffusion blended noise into noise.** Its "clean image" was a
  `randn` tensor, so the `Lerp` mixed Gaussian noise with Gaussian noise and
  the `Visualize` output could not show anything dissolving. It now reads
  `backend/data/images/test_digit.png`, the same real MNIST digit the
  inference example uses, at an alpha where the digit is still legible under
  the grain.

- **Teaching-pack text quoted accuracies the graphs do not produce.**
  *C2-1 Supervised Learning 101*, *C2-3 SVM kernel trick* and *C2-4 Neural
  network solves circles* each promised "≈95%" in the description and on a
  `Print` label; all three return 1.0. *C2-2 Concentric Circles* promised
  "~50%" and returns 0.45, *C2-4 Multi-layer ≠ depth* "≈50%" against 0.4,
  and *C2-5 MLP inline demo* labelled a `Print` "Test accuracy (≈ 0.95 on
  moons)" above a graph that answers 1.0. *C2-5 Train a 784→128→64→10 MLP on
  MNIST* claimed "val accuracy ≈98%" from a graph that computed no
  validation figure at all — it now measures 0.9694 on the test split and
  prints it. *C4-2* kept a label telling the reader to hover the `it` row of
  a heatmap whose 25 axis labels are mostly byte fragments of Chinese. Every
  number in a pack description or note is now one that was read off a real
  run of the file as shipped, and a test runs the `foundations`, `rl` and
  `stats` examples and pins each figure their notes quote to the port it
  came from, so editing a seed or a parameter fails until the note is edited
  with it.

- **Two `deep` pack examples reached the network without saying so.** *C4-2*
  and *C4-4 LLM inference* tokenise real text with the same `Tokenizer` node
  as *Self-Attention 101* and *Multi-Head Causal Attention*, which fetches
  the `cl100k_base` table on its first use — but only the latter two said
  "needs a download" on the card. All four say it now, and each names the
  download in its overview note as a first-run cost.

- **A graph with a note on it would not run outside the editor.** A note is
  a node in the file, of type `note`, and `validate_graph` reported it as
  `Unknown node type: note`. The editor dropped notes in the browser before
  validating, so **Run** worked there and the same saved graph failed at
  `python run_graph.py` with exit 1, and at the routes that run a graph by
  name with a `409 invalid_graph`. Notes and the edges into them are now
  dropped before every other check, so every caller sees what the canvas
  always did. `/api/examples/list` leaves notes out of an example's node
  count as well: the best-explained example is not the most complicated
  one.

- **A node inspected while the graph was running said its data had expired.**
  The engine writes a node's captures when the node returns, and answers `404`
  for anything not written yet; the Inspector read every `404` as expiry. So
  clicking a node mid-run answered "Run data expired — re-run to capture" about
  a node that was, at that moment, running. The fetch was keyed on the run and
  the port set, and a node finishing changes neither, so that line then stayed
  put: the data arrived and the panel never went back for it. Closing the panel
  and reopening it was the only way to see the values.

  Each port now waits on the node that *owns* it — for an input row that is the
  upstream source, not the node on screen — and says so, with "Node is
  running…" or, for one the run has not reached yet, "Waiting for this node to
  run…". No request goes out while that node is still working, and the moment
  it reports a terminal status the row fills itself in, with no reselect. A
  port that has already been read is not read again because some *other* node
  finished, so an upstream tensor is downloaded once rather than once per
  downstream node that completes. The same rule reaches the Node Detail modal's
  Inputs, Outputs and Statistics tabs and the Inspector's Steps tab. The
  Backward tab waits on the run rather than on the node, because gradients are
  written after the whole forward pass.

- **Two `RewardModel` or `MoELayer` nodes built from the same seed could get
  different weights.** A run without a run seed executes the nodes of one
  level at the same time, and each of these seeded torch's process-wide
  random generator and built its layers from it, so two of them on one level
  took turns drawing from it and their weights depended on thread timing.
  *C5-3 RLHF Reward Model*, whose two heads are meant to hold identical
  weights, scored 0.086 and -0.236 on a CI runner against the 0.041 and 0.177
  its note quotes. Both nodes now draw from a generator of their own: the
  same seed always gives the same weights, and they are bit for bit the
  weights a run without the overlap already gave, so no number an example
  quotes has moved.

## [2.8.2] — 2026-09-17

The node list says what a node does, and a Save As can no longer destroy a
graph without asking.

The palette is where you meet a node, and what it handed you was a paragraph:
the library it wraps, the chapter of the curriculum it belongs to, which
sibling to reach for instead, and a sentence about watching each layer's shape
go past. The row is 188px wide and two lines deep, so 112 of its 153 rows ended
mid-sentence in an ellipsis — the one list whose whole job is to say what a
node is for was the one place in the editor you could not read. Every summary
is now a single line, and everything that was not the node moved to a field
with room for it.

The other half of the release is a graph that could disappear. Save As decided
whether it was about to write over an existing graph by sanitizing the typed
title into a filename itself, with a copy of the server's rule — a copy that
disagrees with the rule on 14,049 code points, most of them Chinese. Where they
disagreed no confirmation appeared and the server overwrote the graph anyway.
The editor no longer guesses: the server answers `409` and names the graph it
would have replaced.

### Added

- **Traditional Chinese for 41 nodes that had none.** 13 built-in nodes and
  every node of the `deep`, `edu`, `foundations`, `rl` and `stats` packs
  rendered in English whatever the locale, so a Chinese reader met the node
  list in two languages at once. The ratchet in `test_api_nodes.py` that
  allowed the 13 is now empty: every built-in node is translated, and adding
  one without a translation fails the build.

### Changed

- **The node list says what a node does, and stops.** Every one of the 180
  nodes that ship with CodefyUI — 152 built in, 28 from the first-party plugin
  packs — had its palette summary rewritten to a single line: what the node
  does, and what it puts out when the name does not already say so.
  `DatasetBatch` read *「從資料集（如 Dataset 節點載入的 MNIST）取出一個批次，輸出
  影像張量 (N, C, H, W) 與對應標籤。用來把資料集直接餵進手搭的網路做一次前向傳遞、
  觀察每層 shape。」* and now reads *「從資料集中取出一個批次，輸出影像與對應
  標籤」*. Across the catalog a Chinese summary went from 91 characters on
  average to 20, and an English one from 191 to 48 — short enough that the
  whole sentence now fits the row, where before 112 of 153 rows were cut off
  mid-sentence with an ellipsis.

  What went was everything that was not the node: the library it wraps, the
  chapter of the curriculum it belongs to, which sibling node to reach for
  instead, and sentences about watching each layer's shape go past — which is
  what the entire editor is for.

  None of that is lost. A node now has a second field, `DETAILS`, served as
  `details` on `/api/nodes` and rendered by the config panel and the node's
  Docs tab, where there is room to read it; 168 of the 180 have one. The
  palette list and its hover card show the summary alone. Custom nodes and
  plugin nodes can set it too, and one that does not simply stops after its
  summary. Node search reads both fields, so a search for `sklearn` or
  `nn.Conv2d` still finds the node whose summary no longer says it.

  Two ratchets in `test_api_nodes.py` hold the line, and both are the row's
  measured geometry rather than a taste: at the default sidebar width the
  description box is 188px across at 13px type and clamps to two lines, which
  is 56 Latin characters or 28 CJK. A summary past that is cut off, so past
  that the build fails.

- **The node list is denser.** A row gives up 8px of vertical padding and the
  2px that stood between it and its neighbour — 2px rather than the 4px the
  rule appears to drop, because the margin under one row and the margin over
  the next were always collapsing into one. Rows sit flush and the hover wash
  is what separates one from the next: 10px per row, on a list 153 rows long.
  The text is the size it always was: density that comes out of the type is
  the reader paying for it.

### Fixed

- **Save As could destroy a graph without asking, and Chinese titles were the
  most likely to trigger it.** The editor decided whether a save was about to
  land on top of an existing graph by sanitizing the typed title into a
  filename itself, with a copy of the server's rule. The copy was not the
  rule: it tested `\p{L}\p{N}` against Node's Unicode 17 tables where the
  server uses CPython's `str.isalnum()` on Unicode 14, and the two disagree on
  14,049 code points — every one of them a character the editor keeps and the
  server replaces with `_`. Two thirds of them are CJK — Extensions J (4,298),
  H (4,192) and I (622) — and most of the rest Egyptian Hieroglyphs Ext-A
  (3,995), so this landed hardest on the people most likely to type them.

  Saving a graph titled `模型𮯰` therefore checked a filename nothing occupied,
  showed no confirmation, and then let the server write it over an existing
  `模型_` — a graph gone, with no dialog and no undo. Anyone whose titles are
  plain ASCII never saw it, which is why it survived this long.

  The editor no longer guesses. `POST /api/graph/save` takes an `overwrite`
  flag, and a save that leaves its address to the server now answers
  `409 {"error": "graph_exists", "file", "name"}` when something is already
  there, naming the graph it would have replaced. The editor turns that answer
  into the confirmation dialog it always meant to show, and re-posts with the
  server's own filename and `overwrite: true`. The client-side copy of the
  rule is gone from the safety path entirely; it survives only as a display
  guess, where being wrong costs nothing.

  Two smaller faults went with it. The check and the write now happen in one
  request, so a rename arriving between the question and the answer can no
  longer redirect the write onto a third graph. And the old check folded case
  with JavaScript's `toLowerCase`, which folds more than Windows and macOS
  filesystems do — the Kelvin sign onto `k`, capital sharp s, Cherokee and
  Deseret pairs — so it could warn about a file it was never going to touch
  and then unbind a tab for nothing. Asking the filesystem is exact.

  `overwrite` has three states rather than two, and the third one is
  deliberate: omitted means the sender has never heard of the guard, and gets
  the route exactly as it behaved before. That keeps every save working for a
  frontend build older than this one — `file` only shipped in 2.8.1, so older
  builds name no address on an ordinary Ctrl+S either — and leaves scripts
  written against the documented request body unaffected.

- **18 nodes served their Chinese text as if it were English.** `DatasetBatch`,
  `RandomForestClassifier`, `Argmax`, `ScatterPlot2D` and the whole `edu` pack,
  among others, had Traditional Chinese sitting in `DESCRIPTION` — the field
  that *is* the English text and the fallback for every locale without a
  translation. An English reader got a language they may not read, with no way
  to switch away from it. The Chinese moved to the zh-TW catalog where it can
  be a translation rather than a replacement, and a test now fails on CJK in a
  `DESCRIPTION`.

## [2.8.1] — 2026-09-16

Save becomes a button, and opening a graph stops costing you the one you are
looking at.

2.8.0 gave the saved graphs a panel. What it left in place was a Save that
lived two clicks deep in a menu and, outside a project directory, asked for the
graph's name every single time — then asked a second time whether to overwrite
the file that name already pointed at. Two questions to write a file that
already has a name. Meanwhile a click on a row in the new panel replaced the
canvas in front of you, behind a confirmation, and the row's menu offered three
more ways to open the same graph.

A **save icon** now sits in the toolbar beside Run. A tab that was opened from
a saved graph writes straight back to it; only a canvas that has never been
saved is asked for a name. A click on a row in the **Graphs** panel opens that
graph in a tab of its own, or brings forward the tab already holding it, so
nothing you have open is ever replaced — which leaves the row menu with the two
things it is actually for, **Rename** and **Delete**.

Underneath, the thing that made a promptless save unsafe is gone. `POST
/api/graph/save` had one field doing two jobs: `name` was both the graph's
title and the address of the file to write. So a save could keep the title or
write the right file, never both — which is how, in 2.8.0's project mode, every
save renamed `My Graph` to `My_Graph`, a little further from its own name each
time.

### Added

- **A save icon in the toolbar**, to the right of the Run controls and ahead of
  the File menu. It runs the same Save the menu does, which stays where it is;
  what changed is that the command people use constantly is now one click
  instead of two. A graph that has never been saved still opens the naming
  dialog, and the graph then appears in the Graphs panel — including while that
  panel is open beside it, which previously needed its refresh button.
- **`POST /api/graph/save` takes an optional `file`.** Given, it is the address
  the write targets and `name` is only the graph's title; omitted, the address
  is derived from `name` exactly as before, byte for byte, so an older client
  is unaffected. `file` is never written into the graph file — it is a property
  of the request, not of the graph. The response now also reports the sanitized
  stem it wrote, so a client never has to re-derive the server's own naming
  rule. The field lives on a new `GraphSaveRequest`, not on `GraphData`, since
  `GraphData.model_dump()` *is* the saved document and an address stored there
  would be one more thing every writer had to remember to strip.

### Changed

- **Save writes back to the graph the tab was opened from, without asking** —
  in a project directory or out of one. The binding is not a hidden state being
  guessed at: the Graphs panel marks that row **Current**, so the file about to
  be overwritten is already on screen beside the icon that overwrites it. An
  unbound tab and every explicit **Save As** still ask for a name and still run
  the overwrite guard. A tab restored from a 2.8.0 browser session carries a
  file but no stored title; it is asked for the title once, and what it answers
  titles the file it is already on rather than forking a second copy.
- **A click on a Graphs row opens the graph in a new tab**, or raises the tab
  already holding it, instead of replacing the current canvas behind a
  confirmation. Opening is one action now, so the row menu no longer carries
  *Open in new tab* or *Load onto canvas without binding*; what is left is
  **Rename** and **Delete**, the two verbs that change the file rather than
  what is on screen. Clicking the row for the graph already open in the current
  tab says so rather than doing nothing at all.
- The Graphs panel's header keeps its **Save as…** but no longer draws it with
  the same floppy-disk glyph the toolbar's Save now uses: one mark two hand
  widths apart cannot mean both "overwrite this" and "ask me where".

### Fixed

- **A save no longer renames the graph to its own filename.** `name` was both
  the title and the address, so saving a graph bound to `My_Graph.json` wrote
  `"name": "My_Graph"` into it and the panel's row changed to match — on every
  save, for any title containing a space or anything else the filename rules
  rewrite. Present in 2.8.0 wherever a save was promptless, which was project
  mode; it would have reached everyone the moment Save stopped asking.
- **A save no longer writes whichever tab happens to be active when the dialog
  closes.** The canvas was read through "the active tab" *after* the naming
  prompt and the overwrite confirm, so switching tabs — or closing the one
  being saved — while a dialog was open serialized a different graph into the
  file just named, reported as a success. Everything after a dialog now
  addresses the tab the save started from, by id, while still picking up edits
  made to that tab while the dialog was open.
- **A confirmed overwrite now releases the tab that held the file it replaced.**
  The overwrite check folds letter case, deliberately, because on Windows and
  macOS `My Graph` and `my graph` are one file; the bookkeeping that decides
  which tab owns a file did not. In the gap, a tab kept believing it owned a
  file that had just been overwritten, and its next one-click save destroyed
  the graph that replaced it. The release is now keyed on the file the check
  actually matched.
- **A rename no longer merges two tabs onto one file.** A tab can be bound to a
  graph that is no longer on disk — a Source Control discard keeps the binding
  on purpose, so the tab keeps showing what it has — and renaming another graph
  onto that freed name moved a second tab onto it. Two tabs bound to one file
  is the shape where each one's next save destroys the other's work.
- **A save outside a project directory leaves the filename spelled the way it
  was written.** The non-project write used a plain overwrite, which on a
  case-insensitive filesystem keeps the existing directory entry's spelling, so
  the server believed it had written `my_graph.json` while the folder still
  said `My_Graph.json` and the graph list reported a name no tab could match.
  It now uses the same atomic replace the project path already did.
- A failed cleanup inside that atomic write can no longer replace the write's
  own error with a confusing one.

## [2.8.0] — 2026-09-15

The graphs you have saved get somewhere to be seen.

They were on the server the whole time — save, load and list have been writing
into the graphs directory for as long as there have been graphs — but the only
way to open one was a two-level menu in the toolbar, and there was no way to
rename or delete one at all. So the ordinary way back to yesterday's work was
to import its JSON file again, and a graph saved under the wrong name stayed
under it. Meanwhile the sidebar rail spent one of its five slots on browsing
presets, which is the Nodes tab's list with different items in it.

The Presets slot becomes a **Graphs** tab. Presets move into the Nodes tab as a
category, which puts making one and using one in the same panel, and the
toolbar's Load menu — the same list, one level deeper, with different rules
about what a click does to the canvas — goes with the tab it made redundant.

### Added

- **The sidebar lists your saved graphs.** The rail's Presets slot becomes a
  **Graphs** tab: one searchable list of every graph the server has, most
  recently modified first, with the row the active canvas tab saves back to
  marked. Clicking a row opens that graph into the tab and binds it, so Save
  writes straight back over the file; the row's menu opens it in a new tab
  instead, loads it onto the canvas without binding, renames it, or deletes it.
  The header saves the current canvas under a new name and re-reads the list,
  the footer imports a `.json` file off the disk, and either replacement asks
  first when the canvas is not empty — a row in a list you scroll through is not
  a menu item you aimed at, and the install pushes no undo frame. Saved graphs
  were already stored on the server; what was missing was somewhere to see them.
  The only way to open one was a two-level menu in the toolbar, and there was no
  way to rename or delete one at all, so a graph saved under the wrong name
  stayed under it and the usual way back to yesterday's work was to import the
  JSON file again.

  Behind it, `GET /api/graph/list` now reports each file's modification time,
  and two routes are new: `DELETE /api/graph/{name}` and `POST /api/graph/rename`
  with `{from, to}`. Both go through the same name sanitizing as save and load,
  so a traversal in either direction lands inside the graphs directory as
  underscores rather than escaping it; both handle the `.graph.json` /
  `.layout.json` pair a project directory splits a graph into as well as the
  legacy single file, and both refuse rather than guess when a name matches
  both forms (409). A rename refuses a name already taken (409) and the reserved
  `.graph` / `.layout` endings for the same reason save does; a delete that
  finds nothing answers 404 rather than a quiet success, because the panel had
  just shown the user a row. In project mode each one tells the Source Control
  tab that the working tree changed. When the file deleted or renamed is the one
  the active tab was bound to, the tab is unbound or re-bound rather than left
  pointing at a name that is gone — so the next Save asks where to put the graph
  instead of silently recreating the file you just deleted.

### Fixed

- **A file picked for import that is not a graph is refused rather than
  applied.** `{}` passed every check the import made — `data.nodes ?? []` is an
  empty array, and an empty array is an array — so picking a `package.json`, a
  settings file, or anything else ending in `.json` replaced the canvas with
  nothing, through an install that pushes no undo frame and therefore could not
  be taken back. The payload now has to carry a `nodes` key to count as a graph,
  which a graph holding no nodes still writes, and anything else is refused with
  the same message as unparseable JSON, leaving what is on screen alone. A file
  the browser cannot read at all — a directory picked on Linux, a file deleted
  between the dialog and the read, an unreadable network share — is reported as
  well: `FileReader` answers those by firing `error` and never firing `load`,
  which the import had no handler for, so the click produced no canvas change
  and no message either.

- **`ImageReader` finds a relative image in the working directory, not only in
  the upload store.** A relative path was resolved against `IMAGES_DIR` and
  nowhere else, so a graph that read `data.csv` and `photo.png` out of one
  folder ran only if `CODEFYUI_IMAGES_DIR` pointed at that folder — with the
  image the sole reason that variable had to be set. `CSVReader` has always
  fallen back to the path as written outside project mode, and the asymmetry
  cost real time to diagnose, because nothing about the failure (`Image not
  found: photo.png`) says where the file was looked for. `ImageReader` now
  tries the upload store first and then the path as written, and that second
  step only fires where the old code already raised, so a graph built from the
  upload dropdown resolves exactly as it did — `IMAGES_DIR` still wins when a
  file of that name exists in both places. "As written" means relative to the
  working directory of the process running the graph, so an exported script, a
  batch runner or a judging sandbox that cannot set environment variables now
  reads an image sitting beside it. A canvas run still resolves against
  `IMAGES_DIR`: the server's working directory is the install's `backend/`,
  never the folder a graph is saved in. `ModelLoader` and `FileReader` resolve
  against their own directories and are unchanged, so a graph that also loads
  weights or a text file still needs those set.

### Changed

- **Presets are a category in the Nodes tab, and the toolbar has no Load menu.**
  The Presets tab held a whole rail slot for the Nodes tab's list with different
  items in it, so presets are now a **Presets** group pinned below the node
  categories there — dragged onto the canvas the same way, matched by the same
  search box, and filed under the same beginner-mode rule — which also puts
  making a preset (Export > Export as Subgraph) and using one in the same panel.
  Nothing about a preset itself moved: the drag payload, the config modal, the
  backend routes and every saved graph holding a `preset:` node are untouched.
  The toolbar's **Load** menu goes with the tab it made redundant. It listed the
  saved graphs and held **Import JSON...**, and both are in the Graphs tab now.
  **File** keeps Save, Save As... and Clear Canvas, `Ctrl/Cmd`+`S` still saves,
  and the Export menu is unchanged.

- **The Package Center says less, and fits.** Fifty-four zh-TW strings and
  seventeen English ones are shorter or plainer. The catalog copy names the
  node a pack serves the way the node is named ("WordVector 節點之 GloVe-50d
  詞向量表擴增"), the GPU card's facts are two words shorter each ("GPU:",
  "目前版本"), and the sentence on an Apple Silicon Mac no longer ends by
  restating what its first half implies. The layout stops depending on the
  window: a model row reflows to two lines by the width of its card, so a
  repo id is read in full on a phone or beside the activity pane instead of
  as an ellipsis; a command wraps in the pane and the restart overlay instead
  of scrolling out of sight past its second word; the activity column gives
  way before the cards do; the modal takes nearly the whole screen under
  860 px; and a card whose only install left is its Python packages no
  longer prints "0 B selected" beside the button.

## [2.7.2] — 2026-09-10

The Package Center and the Plugin Center work, and say less while doing it.

The install failures came first. A browser tab that was open across a server
restart held a session token the server had never minted, so every install
answered 403 — which both panels reported as "installing is only allowed from
the computer that runs the server", to a user sitting at that computer. A pack
whose dependencies cannot resolve was reported as an unexplained crash rather
than with the command that does resolve, because the marker uv prints at the
top of its explanation was being looked for in the last forty lines. The GPU
PyTorch card offered Apple Silicon eight builds that have no macOS wheel and
defaulted to a ninth the resolver has always refused. A plugin installed before
this repository moved org could never be updated again, because the record of
where it came from no longer matched the catalog.

Then the text. A hundred and twenty-three strings are shorter or plainer in
both locales, and the surfaces that were saying one thing several ways now say
it once: Settings no longer prints an explanation under all eighteen of its
rows, the Plugin Center opens on its catalog instead of on a text box for a
repository URL, and six Inspector empty states stopped following a headline
with a hint that restated it. Along the way, a good deal of the Inspector and
the Layers editor turned out never to have been translated at all — including
every graph-validation message, which reached the reader as an English toast.

### Changed

- **Less text in the Package and Plugin Centers.** Twenty-one strings are
  shorter or plainer in both locales, and four things that were said twice are
  now said once: the progress bar no longer carries a "Overall progress" label
  above a bar that prints its own percentage, the restart action has one name
  instead of two across two buttons and two confirm dialogs, one sentence
  covers a server with no Plugin Center instead of two identical keys, and the
  filter uses the same word for a state as the pill on the rows it reveals.
  The Plugin Center opens on its catalog: the "Install from GitHub" box, which
  is the rare way in, folds into one line above the filter, so the filter sits
  directly over the rows it filters. Nothing lost an accessible name.
- **Settings stops explaining every row.** The popover printed a sentence under
  all 18 of its rows, so opening it presented about 18 lines of standing prose.
  Five keep a visible description — the ones whose consequence a reader cannot
  get from the row's name — four carry live state, and the rest moved to the
  control's own tooltip. "Optional packs" and "Plugins" were two sections of
  one row each; they are one section now, so the pack and plugin counts can be
  read against each other.
- **Fewer words across the toolbar, the sidebar and the error messages.**
  Fifty-five strings are shorter or plainer in both locales. Two of the three
  near-identical "drag this onto the canvas" hints that stood permanently in
  sidebar footers are gone; the Presets tab keeps its one, because dragging is
  the only way to use a preset.
- **The Inspector's empty states say one thing each.** Six of them were an icon
  over a headline over a hint that restated the headline. The headline now
  names the situation and the hint names the one action. Forty-seven strings
  across the Inspector, the Config panel, the Results panel, the Node Detail
  modal and the Layers editor are shorter or plainer in both locales.
- **One name per control, and it is the one on screen.** Every "turn this on
  and re-run" hint now names the toggle by the label the Settings popover
  actually shows, in both locales, instead of four phrasings across two panels.
  "Parameters" means node parameters again — the Training tab's hyperparameter
  section had been sharing the word — and "ports" is one term in zh instead of
  three.

### Fixed

- **A tab keeps working after the server restarts.** The server mints a new
  session token every time its process starts, and the browser cached the
  first one for the life of the page. A tab left open across a restart — a
  `cdui` restart, or the Package Center restarting the server itself to finish
  a pack that was already imported — held a token the server had never seen,
  so every install, uninstall and Run answered `403`, and the execution
  WebSocket was refused on every reconnect until it gave up. Mutating requests
  now re-read the token once and retry; the WebSocket re-reads it before each
  reconnect attempt, and a reconnect that fails before the socket exists no
  longer ends the retry chain.
- **A 403 says which of the two things it was.** Both the remote-install gate
  and a refused session token answer `403`, and the Package and Plugin Centers
  reported either as "Installing is only allowed from the computer that runs
  the server" — pointing a user sitting at that very computer at nothing they
  could do. The gate's sentence is now used only when the server actually said
  installing is remote-disabled.
- **A pack install that cannot resolve says what to run instead.** `uv` prints
  `No solution found` near the top of a derivation that runs to hundreds of
  lines, and the classifier only ever saw the last 40 — so a resolver conflict,
  which the Package Center already knows how to recover from, was reported as
  an unexplained crash: "installing Sentence embeddings failed (uv exited 1)"
  over 40 lines of bare version numbers. The verdict is now decided line by
  line while the output streams, in the one place that sees all of it, so the
  panel shows the constraint-free command that does resolve. The Plugin
  Center's dependency step had the same window and the same fix.
- **The GPU PyTorch card tells the truth on machines with nothing to switch
  to.** On Apple Silicon it reported the pack as not installed, offered eight
  CUDA and ROCm builds that have no macOS wheel, and its default action posted
  `mps` — which the resolver has always refused, because that acceleration
  ships in the default wheel. Picking a CUDA build took the server down first
  and could only then fail. `installable_variants()` is now what the panel
  offers and what a pick is checked against, `torch_variant()` answers `mps`
  where torch says MPS is available, and a machine already running the build it
  should be running is not offered a restart that reinstalls the same wheel.
  `cdui install` builds its menu from the same table.
- **The GloVe install stops going backwards at the end.** Its convert step
  reports word counts through the item that just finished downloading, so the
  row fell from "66 MB / 66 MB" to "9.8 KB / 391 KB" and the overall bar from
  100% to 0.01%. A frame that carries a caption no longer overwrites the byte
  counters, and the row shows the caption while it converts.
- **An install refused by the other installer says which one.** A pack install
  blocked by a running plugin install (and the reverse) said "Another install
  is already running" while the panel's own activity pane said nothing was
  running. Each now names the other panel and offers a way to it.
- **A plugin whose repository moved can be updated again.** GitHub keeps
  answering at a repository's old address forever, through a 301, so an install
  recorded before a rename or an org transfer kept fetching happily under a
  name the catalog no longer lists — and every rule keyed on that name read it
  as a fork of the pack it actually is. Update answered `reserved_id`
  permanently, and the Official badge went out. The commit GitHub returns
  already names the repository it was served from, so the canonical pair now
  rides along on the resolve that was happening anyway, and the read that
  notices a move corrects the lockfile. The rule that refuses a genuine fork is
  unchanged: a fork is a real repository at its own address and redirects
  nowhere.
- **A refusal says who holds the id, in the reader's language.** `reserved_id`
  reached the update toast as the bare wire token `reserved_id`, and the one
  sentence the panel had said "reserved for a built-in pack" whichever of the
  three things actually held the id. The server now sends which, plus the
  repository when that is the answer, and the panel writes the sentence. A test
  reads every coded refusal the routes can emit and fails when one is answered
  neither by the panel's table nor at a named catch.
- **A ref that does not resolve says so.** GitHub answers 422, not 404, for a
  tag, branch or sha that does not exist, so a typo in a ref was reported as
  "Cannot connect to GitHub" — a network failure on a working network.
- **A row's refused Install reports itself on that row.** It appeared at the
  top of the panel, under the "install from a repository" text field the user
  never touched, worded as though they had typed it, while the row they did
  press said nothing — and nothing at all when the list was scrolled.
- **A refusal no longer outlives the panel.** One attached to a review that is
  still usable survived a close, so reopening the Plugin Center hours later
  answered a request that was long over.
- **Installing a catalog row records it as one.** The row's Install button sent
  `owner/repo` rather than the catalog id, so the install was recorded as
  free-text third-party — no `catalog_id`, and the consent card reporting the
  pack as unofficial. A row with files missing is still reinstalled from the
  repository it recorded, which can be a fork.
- **A plugin directory with no lockfile entry is no longer a dead end.** The
  install was accepted, then failed with "already installed" and a hint about
  `force` that the panel had no control for. It is refused up front, where the
  panel's Reinstall button is.
- **A plugin whose renderer names no node type says so.** Registering one for a
  node that does not exist mounted nothing, silently; it now warns and, where
  it can, names the type that was meant.
- **The Custom Node Manager's close button had no name.** It rendered a bare
  `x` with no label, so a screen reader announced it as "x".
- **Untranslated English in the heatmap and scatter views.** Several strings
  were hardcoded, so a zh-TW reader got a Chinese sentence wrapped around an
  English one.
- **The plugin row in Settings borrowed the pack row's strings.** Its visible
  label and its unsupported state both came from `settings.packs.*`, so editing
  the pack row's copy silently rewrote the plugin row.
- **Untranslated English across the Inspector and the Layers editor.** The
  tensor grid editor had no `t()` call at all, and the step trace, the backward
  view, the port groups, the results panel's image labels, nine of ten palette
  headings and all twelve graph-validation messages were English for a zh-TW
  reader. The validation messages reached the user as toasts.
- **A failure message stayed in the old language after a locale switch.** The
  Inspector and the Stats tab stored what `t()` had returned when the request
  failed, so those lines only caught up when something refetched them.
- **The preset Configure button had no accessible name of its own.** Shortened
  to a bare verb, it read as "Configure" with no object to a screen reader.

## [2.7.1] — 2026-09-08

A smaller frontend build that no longer trips Vite's chunk-size warning. The
single 1.48 MB entry script is now five chunks cut along what changes
together, so after `cdui update` a browser re-downloads only what changed, and
KaTeX is fetched the first time a description with a formula is shown rather
than at startup. Nothing changes in how the editor behaves.

### Changed

- **A smaller, warning-free frontend build.** The single 1.48 MB entry script
  is now five eager chunks cut along what changes together (React, React Flow
  with dagre and d3, the translations, the stores and API layer, the
  components), so after `cdui update` a browser re-downloads only what
  changed, and KaTeX is fetched on the first description that contains a
  formula, the way the code editor already fetches CodeMirror. `pnpm build` no
  longer warns about a chunk over 500 kB. The build fails if a static import
  ever undoes one of the two lazy boundaries or if the chunk layout forms a
  cycle, and CI fails if a chunk grows past the limit.

## [2.7.0] — 2026-09-07

The Source Control tab is complete. 2.6.0 shipped the working tree and the
commit box; this release adds branches, remotes, stashes, fetch, pull and
push, conflict resolution, a paged history, and a diff view that summarises
what a change did to the graph. A graph now records the device it runs on in
its own file, and every runner honours it: the canvas, `cdui run`, the run
API, published apps, exported scripts and the offline runner. Training on
Apple Silicon is 1.5–2.7× faster on `mps` and 1.1–1.2× faster on `cpu`. The
documentation was synced with the code, with new Source Control and Plugin
Center pages and four pages in zh-TW for the first time.

### Added

- **Source control from the editor, part 3 — branches, remotes, stashes, and
  talking to a remote.** The tab stops being read-only about everything except
  your own index. Under the file groups are three collapsible lists, remembered
  between sessions and loaded when they open: every branch, with how far each
  one is from what it tracks and one press to switch to it, create one, rename
  one or delete one; every remote, with the URL git will fetch from and the two
  ways to change that; and the stash stack, with what each entry was called,
  which branch it came off and how long ago, popped or applied in one press,
  or dropped after a confirmation. The branch name in the header is now the
  button that opens that first list. Above them, the header's second row is a
  Sync button when the branch has an upstream and a Publish Branch button when
  it does not — and when there is more than one remote to publish to, it asks
  which rather than guessing. Fetch, Pull, Push and Stash Changes... sit in the
  overflow menu, with Publish beside them while the branch is unpublished and
  the header is not already offering the remote picker, and a row that cannot
  be pressed says why in as many words: No remote yet, Not published, No
  commits yet. Stash Changes... takes untracked files with it, and the message
  is optional. Network operations run in a
  lane of their own, so a slow fetch over a bad connection does not block the
  commit you were about to make — and neither one can be started twice. A
  credential the server does not have comes back as a named refusal in
  seconds rather than as a request that hangs until you close the tab, and the
  two refusals that have a way out carry the button for it: a branch that has
  diverged offers to merge the remote's changes, and one that was never pushed
  offers to publish. A conflict now has a group of its own with git's three
  answers on each row — keep mine, take incoming, or mark the file you fixed
  by hand as resolved — plus one Abort Merge that asks first, and the commit
  button stays live even when settling every file left nothing staged, because
  that is exactly the merge git still wants a commit for. Anything that can put
  different bytes under a graph you have open — a pull, a checkout, a stash
  pop — says how many and offers to reload them rather than reloading them
  behind you. Deleting a branch whose commits are on no other branch asks a
  second time. The header's Refresh re-reads every open list as well as the
  status.
  On a panel narrower than 380 px a row's actions collapse into one menu, and
  a confirm or prompt dialog returns focus to the control that opened it.
  Reading any of these lists is an open read; every button that changes
  something carries the session token. History and the diff view are the part
  after this one.
  - A remote URL is checked as the pieces git will hand to ssh: a host or scp
    path half that is empty or starts with `-` is refused as `invalid_url`, and
    `http://` and `git://` remotes answer 400 `invalid_url` on Fetch, Pull and
    Sync where they used to answer 500. The Remotes list shows a URL with any
    credential in it masked (`***`), and Change URL opens an empty prompt so the
    masked form is never sent back.
  - The server's git honours `GIT_SSH` as well as `GIT_SSH_COMMAND`, and a
    `core.sshCommand` configured in the project repository; the batch-mode
    ssh default is only injected when none of those is set. A fetch or push
    that hangs is killed together with the ssh or credential helper it
    started (the whole process group on POSIX), and a kill that fails answers
    500 rather than 504.
  - Three translated refusals: a remote with that name already exists; the
    remote refused the push (a protected branch or a server rule); the push
    configuration refuses this push (`push.default` or the upstream branch
    name). The server's English hint no longer sits beside a translated
    refusal: `auth_required` gets a translated hint of its own (run
    `gh auth login` or set up an SSH key), and only an unclassified failure
    still shows the server's; git's own text stays under Details.

- **Source control from the editor, part 4 — the history, and what a change did
  to the graph.** The part the one above promised. Under the three reference
  lists is a fourth: History, closed until you open it, one row per commit with
  its short id, its subject, how long ago it was made and who made it. Expanding
  a row lists the files that commit touched, each of them a link into the
  commit; Copy commit id sits on the row on a wide panel and in its menu on a
  narrow one, and says so in a toast; Load more fetches the next thirty. History
  stays off the fifteen-second poll — a poll would throw away the pages you had
  loaded — and is re-read by Refresh, by a commit or an amend, and by anything
  that moves the branch. Every file row in the panel is now a button that opens
  the change it names, and which change that is follows the group it sits in: a
  row under Changes shows what you have not staged yet, a row under Staged
  Changes shows what the next commit will contain, and a file under a commit in
  the history shows what that commit did to it. The view opens over the editor
  as one column or as two side by side, the second derived from the same patch
  rather than from a second download; a conflicted file offers the single column
  only, because a file full of conflict markers has no two sides to pair. A
  binary file and a file with nothing to show each say so in a line; a patch the
  server cut at one megabyte says so above what it shows; and the view draws the
  first 2,000 lines of a patch and says how to read the rest; a large graph JSON
  reaches that limit. git's "No newline at end of file" marker is drawn as a dim
  note on its line. And a saved graph gets a summary above its patch saying what
  changed to the GRAPH rather than to the JSON holding it: nodes added and
  removed, a node whose type changed, a parameter that moved from one value to
  another, edges added and removed — compared by what they connect, so a
  regenerated id is not a change — and, in the layout half of the pair, how many
  node positions moved. Eight lines at most, then a count of the rest, and "No
  logic change" where the two sides mean the same thing and only the text
  differs; a change this first version has no line for leaves the summary empty
  rather than claiming nothing happened, with the patch underneath to show it.
  The history, a commit's files and a diff are open reads like everything else
  the panel reads, and a refusal lands inside the section or the view that asked
  for it instead of over the whole tab; opening a git-ignored path or a
  `.env`-shaped file says "This file is ignored by git." in your locale. The tab
  has a documentation page, [Source
  Control](https://docs.codefyui.com/usage/source-control), and the header's
  Setup guide link opens it: installing git, giving the server a credential it
  can use without ever prompting, publishing a branch, and what the panel's
  messages mean.

- **Every node says which plugin it came from.** Hovering a row in the Nodes
  palette now ends its tooltip with the plugin that registered it, muted and
  under everything that describes the node — and a plugin's node that ships no
  description at all gets that one line rather than no tooltip at all, which is
  what it used to get. The same name is a third thing the two searches match,
  so typing part of a plugin's name into the palette's search box, or into the
  quick search you get by double-clicking the canvas, finds its nodes; before,
  the only way to reach them was the `<plugin-id>:` prefix their type carries
  (`edu:FilterRows`). The template gallery's detail pane uses the same name; it
  printed the id before. Until the Plugin Center's catalog has
  answered — during boot, on a server too old to have one, or after the
  network dropped — the id stands in, because **From plugin: edu** is already
  true and a line that waits for the catalog is a line that flickers in on
  every page load.

- **A graph carries its own device.** Next to Run is a control that assigns
  the device this graph runs on; the choice is written into the graph file as
  `settings.device`, so it is saved, tracked by git and honoured wherever the
  graph is opened — by the canvas, `cdui run`, the run API, published apps,
  exported scripts and the offline runner alike. Settings keeps the
  browser-wide device, now described as what new graphs and graphs with no
  assigned device use, and shows the best device this server can see as a
  hint. Sweep children run on their parent graph's device. The per-node
  **device** parameter stays for older graphs, sits under Advanced on every
  node, and lists the same devices as the two other selectors.
  - The graph file gains an optional top-level `settings` object (`{"device":
    "cpu|auto|cuda|cuda:N|mps|mps:N"}`), written by Save only when a device is
    assigned, so unassigned graphs stay byte-identical. In a project it lives in
    the git-tracked logic file. A bad value is refused: 400 from the run and
    sweep routes, an `execution_error` frame on the WebSocket, 422 from Save,
    and an `invalid_settings` finding from `cdui project validate`. Before, a
    top-level `settings` key was ignored.
  - Every device parameter's option list is now the list this machine offers,
    for exposed preset parameters as well; `TextGenerate` and
    `PerplexityEvaluate` gain `mps`. A stored run's `options.device` is the
    device the run was submitted with, filled in from `settings.device` when the
    client sent none (an `auto` stays `auto`; the resolved device is the row's
    `queue_key`), and `cdui run` prints `<device> (graph)` in that case.
  - Plugin API: `getGraph()` includes `settings.device` when assigned, the
    graph-changed subscription fires and the document revision bumps on a
    device change, and `openGraphs` accepts `settings.device`.
  - Global keyboard shortcuts no longer fire while a `<select>` has focus.

- **Two new docs pages, and four pages in zh-TW for the first time.**
  [Source Control](https://docs.codefyui.com/usage/source-control) and
  [Plugin Center](https://docs.codefyui.com/usage/plugin-center), in both
  locales; zh-TW twins of Version Control Your Graphs, Graph as a Function,
  Publish and Example Projects; and the rest of the documentation synced with
  the current code, including the API reference, the Run Queue page and the
  CLI reference. `cdui --help` lists `--version`, `run --deterministic`, the
  whole `cdui plugin` and `cdui project` groups.

### Changed

- **Training on Apple Silicon is 1.5–2.7× faster on `mps`.** Measured on an M3
  MacBook Air with torch 2.11, one epoch of three shipped examples on `mps`,
  with cool-down gaps between runs: CNN-MNIST 11.2 s → 4.1 s, ResNet-CIFAR10
  12.1 s → 5.1 s, GPT-Mini 19.9 s → 13.1 s. On `cpu`: 13.7 s → 11.5 s,
  27.4 s → 24.4 s, 22.4 s → 20.8 s. Weights, gradients and per-batch losses
  are unchanged. Epoch averages are now summed in float32 on the device and
  converted once, so a logged average can differ from 2.6.0 in its last
  digits.
  - `TrainingLoop` and `DiffusionTrainingLoop` no longer call `loss.item()`
    per batch, and `EvaluateModel` no longer reads its correct-count back per
    batch. That call is a host/device synchronisation; on MPS it drains the
    Metal command queue and cost about 6 ms of a 10 ms step. The running
    loss, validation loss and validation correct-count accumulate on the
    device and are read back once per epoch, at each `batch_metrics` point,
    and for each progress frame the throttle sends (`ProgressThrottle.emit`
    accepts a payload factory). The gradient norm stays on the device until a
    `log_interval` step records it.
  - `Dataset` applies the default `ToTensor` + `Normalize` pipeline per batch
    for MNIST, FashionMNIST, CIFAR10 and CIFAR100, through `__getitems__`.
    Output is bit-identical to the per-sample path; host time per epoch is
    about 11× lower. A wired transform chain, a `target_transform`, a
    `TransformNode` installed afterwards, SVHN and STL10 use torchvision's
    per-sample path. The dataset object is a module-level subclass of the
    torchvision class and its `.transform` a `Compose` subclass;
    `isinstance` checks still hold.
  - The determinism scope skips `torch.use_deterministic_algorithms` on exit
    when the setting did not change. The first call imports `torch._dynamo`
    and `torch._inductor` (about 0.5 s), which the first run in every server
    process paid.

- **An out-of-memory failure on MPS reports the allocator's numbers and
  releases its cache**, matching the CUDA path: live memory, reserved memory
  and the working-set ceiling Metal recommends for the process.

- **Mixed precision stays off on MPS, with the measured reason recorded.**
  bf16 and fp16 autocast run on torch 2.11 and measured 1.8–3.3× slower than
  fp32 with no memory saving. `amp.py`, the Training Memory page and the new
  "Performance on Apple Silicon" section of Device Backends carry the numbers.

- **`--device auto` means the best accelerator present.** `cdui run --device
  auto` and `"device": "auto"` on the run API resolve to the best device the
  server can see (`cuda`, then `mps`, then `cpu`); an exported script's
  `--device auto` resolves to the best device on the machine running it.
  Before this change, `cdui run` and the run API resolved `auto` to the CPU
  while the exported script already picked the best accelerator; the three
  now agree. Leaving the device out means the graph's own device, else CPU.
  `cdui run` and exported scripts no longer default to `auto`, so nothing
  moves a run to a GPU unasked. Two consequences for an upgrade: a client
  that still sends an explicit `auto` (an older `cdui run` binary, a
  hand-written request body, a published-app invoke) runs on the accelerator
  after upgrading the server, where it ran on the CPU before; and a script
  exported from a graph with no assigned device now defaults to the CPU,
  where a 2.6.0 export defaulted to `auto`. Scripts exported before this
  release keep their baked default.

### Fixed

- **Four things the Source Control and Plugin Center panels said wrongly, found
  by driving the whole wave in a browser.** Publishing to a repository that is
  not there answered "Could not reach the remote" whenever the remote was an SSH
  one: the connection worked, the repository is simply gone, and GitHub says so
  in a voice of its own — `ERROR: Repository not found.` — before letting ssh's
  ordinary "Could not read from remote repository" follow it, which is the line
  the classifier read. That state is now `not_found` (404), as it has always
  been over HTTPS, and the panel says "Not found" where it said "Could not reach
  the remote"; a script keyed on the old 409 `network` code for this case will
  see the new one. The classifier anchors on the full opening `ERROR: Repository
  `, which keeps a commit hook's ordinary output off this row. In the commit
  diff, the summary above a graph's text diff named a node with no label by its
  raw id — and every node the palette, an example or a paste inserts carries a
  generated one, so a parameter edit read `f256484a-51e0-49b4-8134-4aea94b5fd68:
  default ...`. It now reads `GraphInput f256484a`: the node's type plus the
  first eight characters of the id, with an id of sixteen characters or fewer
  still printed as it is, a renamed node still called by its name, and a
  preset's inner nodes named by the same rule. And in the Plugin Center, a
  screen reader no longer hears how a job ended twice: the result banner
  announces the ending, and the pane's hidden running commentary, which used to
  read out the same sentence a second time, now stops where the banner starts —
  nothing on screen moves, because that commentary was never on screen. An
  uninstall now replaces the finished install's banner with its own result —
  which Python packages stayed, the line that removes them with the server
  stopped, and the command that puts the plugin back — instead of leaving
  "Installed X." standing over a card that already says Removed; Dismiss puts it
  away.

- **Unstage everything clears both halves of a staged rename.** git reports a
  staged rename as one record with two paths, and the whole-tree unstage named
  only the new one, which left the old name staged as a deletion the user
  never made.

- **A translated string no longer breaks on a value containing `$`.** Every
  placeholder value was passed to `String.replace` as a pattern, so a label
  holding `$'`, `` $` ``, `$&` or `$$` rewrote the sentence around it. Values
  now go in verbatim.

- **Concurrent first callers after a server restart no longer get a spurious
  "git is too old".** The version probe runs under a lock.

## [2.6.0] — 2026-09-05

Two things that used to need a terminal now happen in the editor: putting a
project under version control, and installing a plugin. Neither is a button
that shells out — the first is a git service that runs the host's own git
against the open project directory and nothing else, the second a Plugin
Center that reads a plugin's manifest and shows you what it asks for before a
byte of the repository moves. The plugin rules the CLI privately owned moved
into the backend to make the second one possible, which is why `cdui plugin`
and the panel are now two front ends over one implementation rather than two
implementations that would have drifted. Also here: the Windows fix for a
black window that appeared beside every `cdui start` and stopped the server
when it was closed.

### Added

- **Source control from the editor, part 1 — the git service and the read and
  commit routes.** `/api/git` runs the host's own `git`, with the host's own
  credentials, against the open project directory and nothing else — never the
  CodefyUI checkout, and never a repository the project happens to sit inside,
  which is reported as its own state rather than quietly operated on. Every
  call is non-interactive: a missing credential comes back as a fast, named
  error instead of a server hung on a password prompt nobody can see. Every
  path, ref, name and message is checked against a closed grammar before it
  reaches an argument list, and there is no shell in between. This first part
  ships status, stage / unstage / discard, commit and amend, init (with the
  same `.gitignore` and `.gitattributes` `cdui project init` writes, whose
  first line is `.env`), the commit identity and where it is configured, the
  log, the files of one commit, and diffs; branches, remotes, stashes and the
  sidebar tab itself follow. A dotenv file is refused at every ref, so a secret
  committed once is still never served back through an open read, and anything
  git says on the way out is scanned for a credential — a token inside a remote
  URL is masked while the host and the path stay, because which remote failed
  is the half of that sentence worth reading. A path that goes through a
  symbolic link or a Windows junction is refused rather than followed —
  reading one would serve the file at the other end of it, and discarding one
  would delete that file — and the whole-tree buttons hold to the same rule:
  they skip whatever a link redirects and say what they skipped, rather than
  quietly staging a folder that is not part of the project. The limit of that
  guard is worth stating plainly — a hard link is indistinguishable from the
  file itself, and making one on the server already takes the local write
  access that would let somebody copy the file anyway. Writing needs the
  session token every other mutating call needs; reading is open, like every
  other read in the app.

- **Source control from the editor, part 2 — the tab.** The sidebar's fifth
  tab is the working tree: what has changed since the last commit, staged in
  one group and everything else in another, every row one press from being
  staged, unstaged or thrown away, and a message box that commits the index —
  `Ctrl/Cmd+Enter` commits without your hands leaving it. Behind the commit
  button are the two that need a decision: commit everything, and replace the
  last commit, which takes an amend that changes nothing but the message. A
  project that is not a repository yet gets an Initialize button rather than
  an empty panel, and a commit git refuses because it does not know who you
  are opens the name and email form in place, above the box you were typing
  in, showing which of the two is already set and where it came from. Saving
  a graph does not wait for the next poll: the panel is told, so the two files
  a Save writes — the graph and its layout — are under Changes about half a
  second later, and the layout half can be folded away and counted rather than
  listed, because it is the half nobody reviews. The one thing the tab does
  that reaches back out of itself is worth knowing about: discarding changes
  can put an older version of a graph under a tab you have open, so it says
  how many and offers to reload them rather than reloading them behind you —
  and that offer stays on screen until you answer it, because a warning that
  vanishes after four seconds is a warning nobody who looked away will ever
  see. Branches, remotes, history and the diff view are the parts after this
  one, and nothing in this tab reaches a network, because there is nothing
  here — no fetch, no pull, no push — to reach one with. Everything in the
  panel that writes carries the session token: staging, committing,
  initializing, saving your identity. The status behind them is an open read.

- **The Plugin Center can read a plugin before you install it, and then
  install it.** Four routes, and the shape of them is the point: `POST
  /api/plugins/inspect` reads one source — a catalog name, an `owner/repo`,
  a URL — and answers with everything a person needs in order to decide,
  read from the manifest at ONE resolved commit and not from the repository
  it lives in. What the plugin is, what it would add to your Python
  environment, which capabilities it declares, which modules it asks to have
  the security scan turned off for, whether it ships JavaScript that will run
  in your editor, and — the half only this install can answer — whether you
  already have it, and what is new since the version you agreed to last time.
  `POST /api/plugins/install` then installs the manifest that was inspected,
  at that same commit: consent to a manifest that is not the manifest being
  installed is not consent, so a tarball that grew a capability, changed its
  id, or added a module to its allowlist between the two is refused rather
  than installed. `GET /api/plugins/jobs/{id}/events` follows the install
  step by step with a download bar, and `POST /api/plugins/jobs/{id}/cancel`
  stops one, cleanly enough that nothing half-written is left behind.
  Installing needs the session token and, unless a lab server deliberately
  opts out, the browser to be on the machine running the server; following an
  install is open, like the Package Center's.

- **A plugin can be removed from inside the app, and you are told what
  removing it left behind.** `DELETE /api/plugins/{id}` takes away exactly
  what this install downloaded and nothing else: a pack fetched from GitHub
  loses its directory, a pack that ships in this release keeps its files —
  they belong to the release — and is remembered as removed, so
  `cdui plugin sync` leaves it alone until you ask for it by name again, and
  a directory you linked with `cdui plugin link` stays exactly where you put
  it. What no uninstall touches is the plugin's Python packages: removing
  packages from inside the interpreter that imported them is how you end up
  with a half-loaded server still answering requests. So the answer names
  them instead, with the `uv pip uninstall` line to run once the server is
  stopped — an uninstall that silently leaves packages behind is the half of
  the story you would otherwise find out about from a disk that never got
  smaller. And when the directory will not delete, which on Windows usually
  means something is holding a file open, nothing is removed at all: the
  plugin stays installed and the refusal names the directory that is still
  there, rather than dropping the only record of files that are still on
  disk. Behind the same two gates an install is — the session token, and the
  browser being on the machine that runs the server.

- **A plugin can be updated from its own repository, and asks again only when
  it starts asking for more.** `POST /api/plugins/{id}/update` re-reads the
  manifest at whatever commit that repository has now, and answers one of
  three ways: the commit you have is the one that is there, so there is
  nothing to do; the new version wants nothing beyond what you granted last
  time, so it is already installing and you get the job to follow; or it
  wants more, and you get the review screen an install shows plus exactly
  what grew — the capabilities and the modules this version adds to the ones
  you agreed to. Only that last case stops to ask, because a version that
  quietly starts wanting the network is the supply-chain shape an update can
  actually catch. Two things an update will not do, in the panel and in
  `cdui plugin update` alike: it never installs a *different* plugin — a
  repository whose manifest now declares another id is refused rather than
  fetched, because updating one plugin and ending up with another, possibly
  on top of one of that name you already had, is not an update; and it leaves
  a plugin you had switched off switched off — which the console now says out
  loud after the success line, so an update that ends with the plugin's nodes
  still missing from the palette does not read as one that failed. A pack that
  ships in this release and a directory you linked for development are refused
  with the reason rather than fetched too: the first updates with
  `cdui update`, and the second is already whatever is on its author's disk
  right now.

- **`GET /api/plugins/catalog` — everything you can install and everything
  you have installed, in one listing.** The read half of the Plugin Center.
  Two documents that do not know about each other answer half the question
  each — the catalog this build ships says what can be installed by name, the
  lockfile says what this install actually did — so they are merged once, on
  the server, into one row per plugin with every field on every row: a card
  never has to ask whether a key is there this time. A row says which state
  it is in, including the two that used to be invisible: a pack you removed
  on purpose reads `removed` rather than looking like one you have never had,
  and an entry whose files are gone reads `missing_files` rather than drawing
  as a normal installed row whose nodes have all silently vanished. It also
  says what nodes the pack would add before you install it — read as text off
  the sources, never by importing them, because importing a pack to find out
  what is in it is exactly what installing it means. Open, like
  `GET /api/packs`: it is a read the editor draws a panel from, and it
  touches no network.

- **Three official plugins install by name.** `graph-copilot`,
  `self-learning` and `official-template` are in the catalog, so
  `cdui plugin search` lists them and `cdui plugin install self-learning`
  fetches the repository the catalog names instead of asking anyone to
  remember `CodefyUI/CodefyUI-Plugin-Self-Learning`. Each of those ids is
  reserved *to* the repository the catalog names it with: the plugin's own
  author can still install their own repository under its own id, and a fork
  claiming `self-learning` is refused instead of quietly taking the official
  pack's place. Installing by name also checks that the repository's manifest
  declares the id the catalog advertised, so a card can never describe one
  pack while the install fetches another. And the badge saying CodefyUI
  vouches for a plugin is earned by where the files came FROM, not by the id
  on a manifest, so a pack installed from anywhere else is listed as exactly
  what it is. `cdui plugin update` keeps that record too, so a pack installed
  by name still reads as the official one after its first update.

- **`CODEFYUI_GITHUB_TOKEN` and `CODEFYUI_ALLOW_REMOTE_PLUGIN_INSTALL`.**
  Unauthenticated GitHub allows sixty requests an hour per IP, which a
  classroom behind one NAT can exhaust in a morning; export a token and the
  plugin installer's GitHub calls use it. It is read per call, so a token
  exported after the server started still works, and no copy of it is kept.
  The second is the same loopback gate the Package Center has, for the
  install routes above: installing a plugin puts third-party code
  where this process will import it, so the answer to "who may install one"
  is "whoever is sitting at this machine" unless a deliberate classroom or
  lab server opts back in with `CODEFYUI_ALLOW_REMOTE_PLUGIN_INSTALL=1`.

- **The Plugin Center: teaching packs and GitHub plugins, installed from the
  editor.** Until now the only way to add a chapter's nodes was a terminal and
  `cdui plugin install`, which is a different window, a different skill and,
  in a classroom, a different person. The panel opens from the sidebar's
  Custom & Plugins tab and from Settings, and lists what this server has
  alongside what it can fetch: every built-in teaching pack, every plugin
  already on disk, and anything on GitHub you name as `owner/repo`, with an
  optional `@tag`. Naming a repository does not install it — it downloads the
  manifest and shows you what you would be agreeing to: who wrote it, which
  Python packages it wants, whether it ships a UI that will run inside the
  editor, and each capability it asks for spelled out as the sentence it
  actually means rather than as a word like `filesystem`. When it asks for a
  capability, or to have the import scan turned off for a module, Install
  stays disabled until you accept that in as many words. From then on the row
  is the whole lifecycle: enable, disable, update to the latest commit on its
  ref, and uninstall, which asks first and says the two things that follow —
  graphs using its nodes stop running, and the Python packages it pulled in
  stay. An install reports itself while it runs, step by step, and its nodes
  appear in the palette when it lands, without a page reload; disabling takes
  them straight back out. Nothing here is a second implementation of the CLI:
  the panel and `cdui plugin install` are two front ends over one install
  function, so a plugin installed by either is the same plugin to the other,
  and when a job cannot finish, the panel hands you the exact command to
  finish it in a terminal. Installing is gated to whoever is at the machine,
  like the Package Center; on a shared server the buttons say so instead of
  failing when pressed.

### Changed

- **A plugin cannot be switched on, off or removed while its own install is
  running.** `POST /api/plugins/{id}/enable`, `/disable` and the delete
  answer with the id of the job to wait for, instead of rewriting a lockfile
  entry the install is halfway through writing — which is how a plugin ends up
  on disk with nothing pointing at it, or with an entry pointing at a
  directory that was just taken away. Another plugin's install blocks none of
  the three: two plugins are two directories and two lockfile keys, and a long
  download of one pack has no business freezing the switches on all the
  others.

- **`cdui plugin install` shows you the plugin before it downloads it, and
  installs it the same way the panel does.** The command used to fetch the
  whole repository, unpack it, and only then print what it asks for, ask
  whether that was acceptable, and notice that the plugin was already
  installed or that its id is one this build reserves. Now the manifest is
  read first — one small file, at the commit the install would use — and
  everything that can be decided from the manifest refuses the install there,
  before a byte of the repository moves. (Two refusals still cannot be: the
  security scan reads the code, and the check that the downloaded manifest is
  the one you agreed to needs the download to compare against.) What follows
  is exactly the install the Plugin Center runs: one implementation, so the
  console and the panel cannot come to disagree about what an install does or
  what a failure is called. One consequence to know about: "already
  installed" is now decided by your lockfile rather than by whether the
  directory is there, so re-installing over a plugin whose files were deleted,
  or over one you have linked with `cdui plugin link`, asks for `--force`
  where it used to go ahead silently. Installing a built-in pack also records
  which catalog entry it came from.

- **A plugin's Python packages install add-only, and say so when they
  cannot.** They now go through the Package Center's constraints file, which
  pins every package the running server has already loaded — so a plugin
  asking for `numpy<2` can no longer quietly downgrade the numpy your session
  is holding open, under a learner who only wanted one more node. When the
  resolver says that cannot be done, the answer is not "the plugin is broken"
  but "not while the server is running", and the exact command to run with it
  stopped is printed. `cdui plugin install` exits 3 for that — its own code,
  because retrying it will fail the same way until the server stops — and 130
  for a Ctrl-C, which now stops the install cleanly rather than leaving a
  half-written download behind. `cdui plugin link` installs a linked plugin's
  packages by the same rules.

- **The plugin rules the CLI owned now live in the backend.** What a manifest
  may say, what `owner/repo@ref` means, which packs the catalog ships, which
  imports the sandbox gate refuses — all of it lived in `scripts/plugins.py`,
  which the server cannot import, so a Plugin Center in the browser would
  have had to grow a second copy of every one of those rules, and a second
  copy of a security rule is the kind that drifts quietly. They moved to
  `backend/app/core/plugins/` and `cdui plugin` became a front end over them:
  the same commands and the same output wherever a test asserted it — every
  test the CLI already had still passes untouched, which is what says so —
  plus a few refusals that got sharper. `cdui plugin link` and
  `cdui plugin new` now refuse an id that names a route under
  `/api/plugins/`, which is an id no plugin could ever be reached under; and
  a downloaded tarball holding more than one top-level directory is refused
  rather than installed from whichever one the filesystem listed first.

- **The Package Center's job runner is shared code.** The one-job-at-a-time
  runner with a cursor and a long poll that `backend/app/core/packs/` had is
  now `app.core.jobs`, so the plugin installer landing next runs under the
  same lock rules rather than a second copy of them. Nothing about installing
  a pack changes.

- **`cdui project init` pins `*.json` to LF.** The scaffold's `.gitattributes`
  gains `*.json text eol=lf`. A project's graphs and layouts are its source,
  the server writes them with LF endings, and a Windows checkout with
  `core.autocrlf=true` handed them back as CRLF — so every save rewrote every
  line, and a one-node change was reviewed as a whole-file diff. An existing
  `.gitattributes` is never rewritten, so this reaches projects scaffolded from
  here on.

### Fixed

- **`cdui start` on Windows no longer puts an empty black window on the
  desktop that kills the server when you close it** ([#420]). The window was
  the server's own console, not the launcher's, and it appeared because of a
  flag that reads as exactly right: the background server was started with
  `DETACHED_PROCESS`, meaning no console to inherit and no console to be
  Ctrl-C'd through. That holds for a program. It does not hold for
  `backend/.venv/Scripts/uvicorn.exe`, which in a uv-built venv is a launcher
  shim rather than a program — it spawns the real interpreter as a child of
  itself, and Windows answers a detached parent's console-less child by
  creating a brand-new *visible* console for it. So every `cdui start` left
  an empty window titled with the shim's path sitting over the desktop, and
  closing a window nobody asked for sent `CTRL_CLOSE_EVENT` to the server
  behind it. The server is now started with `CREATE_NO_WINDOW`, which gives
  the same chain one console with no window at all: nothing to see, and
  nothing to close. It is still just as detached — its own console means the
  launching terminal's close cannot reach it, and its own process group keeps
  Ctrl-C away — and closing the terminal you started it from still leaves it
  running. The same flag was wrong in two more places for the same reason,
  and both are fixed with it: the relaunch that brings the server back after
  a restart-mode install from the Package Center, and the spawn of the
  restart helper itself, where the window a user closed would have sent that
  same event into `uv` midway through rewriting their virtual environment.

- **A plugin's `assets/` were served from a mount built at startup — and in a
  released build, never served at all.** Every installed plugin's `assets/`
  directory was attached to the server once, while the startup lifespan ran,
  so a pack that arrived afterwards — which is the entire premise of
  installing one from inside the app — had a URL for each CSV and image it
  shipped and nothing behind it until someone restarted. In a released build
  it was worse than that everywhere: the single-page-app catch-all is
  registered when the app module is imported and those mounts only when the
  lifespan runs, and routes match in registration order, so every
  `/plugins/<id>/assets/<file>` was answered by the catch-all with the
  editor's own `index.html` and a 200 — a node reading its pack's CSV was
  handed a web page. `/plugins/<id>/assets/<file>` is now served by a route
  that looks the plugin up per request: the same URL and the same files, but
  a pack is servable the moment it is installed, and a pack you disable stops
  serving its files at once rather than at the next restart.

- **One unreadable manifest emptied the plugin list, and the lockfile was
  written in place.** A `cdui.plugin.toml` with a byte that is not UTF-8
  raised out of the reader that promises to answer "no metadata", so a single
  malformed pack took `GET /api/plugins` and `cdui plugin list` down with it
  instead of showing up as a pack with nothing to say. And the lockfile — the
  only record of what you have installed — was rewritten in place, so a
  crash, a full disk or a killed process partway through left half a JSON
  document, which reads back as *no plugins at all* while every one of their
  directories is still on disk. It is now written beside itself and renamed
  atomically, so a reader sees the old file or the new one and never the
  write in progress.

- **The full-size attention and embedding viewers survive the card that
  opened them scrolling out of view** ([#324]). Since [#321] the canvas
  renders only the cards inside the viewport, and each viz card kept its
  "View full" heatmap or scatter viewer as its own local state — so a window
  resize, a browser zoom, Shift+L or Ctrl+Z while the viewer was up unmounted
  the card and took the viewer down with it. The viewer is now one component
  at the app root, driven by the tab the way the node-detail, preset and
  layers modals already are: a card only asks for its viewer, and the host
  reads the node's output from the store and stays up until you close it.
  Deleting the node, collapsing it into a block or opening another document
  closes it, and Enter no longer opens the node-detail modal over it.

- **Light-theme diagram exports: the card colours differ in lightness, so a
  red-green colour-blind reader can tell the categories apart** ([#390]).
  [#323] parted the wire ambers; the fourteen card hues still sat at one
  lightness, so RNN and Tensor Operations were 0.01 L* apart and the closest
  pair under a deuteranopia simulation measured 2.13 dE00 — one colour. Each
  category now has its own lightness tier (LLM, Classical, Data Flow, Utility
  and Tensor Operations sit darker; every hue stays its canvas hue), and the
  closest pair is 6.7 dE00 under both deuteranopia and protanopia. The
  contrast gate now simulates both deficiencies for every export palette and
  holds the light cards to the same lightness-parting rule as the wires, so
  the class cannot come back.

- **The Custom & Plugins tab's enabled/disabled chip comes from the token
  layer.** Its green and grey washes were written as literal `rgba()` values,
  which nothing checks: the contrast gate reads `tokens.css`, so a colour
  spelled out inside a component stylesheet is invisible to it. That is how
  the same "Enabled" that the Package Center draws from tokens ended up a
  slightly different colour one panel away. The chip is now the shared pill
  both centers use, which leaves no hard-coded colour anywhere in that tab.

## [2.5.0] — 2026-09-01

Twenty-four commits since 2.4.1, around three themes. The Package Center
installs the optional four hundred megabytes a lesson needs from inside the
app, and the LLM, embedding and RAG nodes that need those megabytes arrive with
it. Sweeps search a parameter space in one request and hand back a ranked table.
The plugin frontend contract reaches `apiVersion 5`, where a plugin gets the tab
strip, whole-tab snapshots, compare-and-swap writes and six more agent canvas
operations. `Conv2dKernel` is retired; `Conv2dExplicit` picks its own kernel.

### Added

- **Sweeps: search a parameter space in one request instead of babysitting
  thirty runs.** Hand CodefyUI one graph and the values you want to try —
  learning rates, weight decays, layer widths, anything a node parameter can
  hold — and it builds a complete graph per combination, queues every one of
  them on the device queue you already use, and gives you back a single table
  ranked by whichever metric you said to optimise ([#140]). A grid tries every
  combination; a random search takes a seeded sample of them, and the same seed
  always produces the same list, so a result you report is a result someone else
  can reproduce — the search runs on your own machine, with no model deciding
  anything. Up to 32 variants over at most 4 parameters at a time, so a typo in
  a range cannot fill a disk. Download the table as a spreadsheet with one row
  per variant to compare, chart or hand in. Ask a sweep to stop and its queued
  and running variants stop, keeping whatever numbers they had already recorded,
  so a search you cut short is still a search you can read. Each variant is an
  ordinary run you can open and inspect — and its score stays on the table even
  after retention deletes that run, which is the difference between a comparison
  you keep and one that quietly empties. A parameter the sweep cannot actually
  reach is refused up front and named, rather than run as a batch of identical
  variants that all silently ignored it. The Runs panel for driving this from
  the canvas is still to come; for now it is the HTTP API.

- **Plugin frontend contract apiVersion 5: a plugin gets the tab strip, and
  an agent gets four more kinds of edit.** `api.workspace` lets a plugin open
  a graph as a labelled, optionally read-only editor tab without moving the
  user off the one they were on, read any tab whole, and write to a named tab
  only if its `revision` still matches the one it was holding ([#341]). That
  replaces the only guard a plugin had — stringifying the whole graph before
  and after and comparing — which a settling auto-layout was enough to
  invalidate, so a correct promotion got refused for no reason. The write
  refuses in a fixed order and without a side effect at any step: an unknown
  tab, then a read-only tab, then a tab whose canvas is showing a block's
  insides, then a stale revision — and a mismatch hands back the CURRENT
  revision, so the plugin re-arms without a second read that races the same
  way. `atomic: true` is the all-or-nothing preflight the first consumer was
  getting by re-implementing our own reducer; the real one already works on
  copies, and the full-length results still say which op was wrong.
  `onChanged` reports added tabs, document changes, activations and closes
  across every tab, with the writing plugin's id attached so a plugin can
  ignore its own edits. Tabs a plugin opens do not survive a reload unless it
  asks for that, and the tab bar shows a read-only badge and names the plugin
  that opened a tab. Six new graph operations come with it ([#342]):
  `move_node` places one node and brings its bound notes along, so a model
  can stop reaching for `auto_layout` — an op that throws away every position
  the user arranged; `set_segment` / `remove_segment` mark a subsystem with
  the overlay the Teaching Inspector already draws; `add_note` /
  `update_note` write the sticky note the canvas already has; and
  `set_node_meta` names a node. The whole batch is still one Ctrl+Z.
  Feature-check with `api.apiVersion >= 5` or
  `typeof api.workspace?.openGraphs === "function"`; apiVersion 4 is frozen
  under its own contract assertion, as 3 and 2 were.

- **Package Center — the optional four hundred megabytes a lesson needs now
  install from inside the app.** A stock CodefyUI is deliberately small
  enough to hand to a classroom, which means the parts a sentence-embedding
  lesson needs — `sentence-transformers`, small embedding models, a real
  400k-word GloVe table, an accelerated PyTorch build — were not in it, and
  the only way to get them was a terminal, a pip spec, and a guess at which
  versions this build was tested against. A curated catalog
  (`backend/app/core/packs/`) is now the whole allowlist — no pip spec, repo
  id or URL from a request body ever reaches a subprocess — and five routes
  under `/api/packs` start an install, follow its log and byte-by-byte
  progress over a long poll, stop it mid-file, and delete a downloaded model
  to get the disk back. Every live install runs under a constraints file
  pinning each distribution already in this interpreter to the version it
  has, so an install can only ADD: nothing already imported by the running
  server can be replaced, which on Windows would fail halfway through and
  everywhere else would leave the process running code that is no longer on
  disk. A pack that *must* replace something imported (the CUDA/ROCm torch
  build) refuses to run live and prints the command to type instead.
  Mutating routes are refused unless the server is bound to loopback —
  starting an install runs a package manager against the interpreter serving
  the request — with `CODEFYUI_ALLOW_REMOTE_PACK_INSTALL=1` to opt a
  deliberate classroom or office instance back in.

- **`cdui packs list|status|install|remove`** — the same installer from a
  terminal, over the same code path as the panel, for the packs that cannot
  be installed while the server is running and for anyone who would rather
  not. `status` also reports which PyTorch build this venv has and what to
  run next; `remove` deletes one downloaded model and prints the
  `uv pip uninstall` line for the packages it deliberately leaves alone.

- **A node can declare the pack it needs, and a dropdown can declare one per
  option.** `/api/nodes` now carries `requires_pack` on each node definition
  and `option_packs` on each SELECT param (option value → pack id), so an
  editor can show that an option is one download away instead of letting the
  run find out. The first nodes to set them ship in this same release —
  `WordVector`'s new backends and `TextEmbedding`, below — and what the
  editor shows is only half of the promise:
  `require_pack()` raises naming the pack, and a graph run never downloads
  — four hundred megabytes arriving mid-run, on a classroom connection, with
  no progress bar and no way to cancel, is not something a Run button may do.

- **`/api/health` reports `boot_id`**, the identity of the process that
  answered. A client waiting out a restart cannot tell "the server came back"
  from "it never went down" by whether the route answers; a changed `boot_id`
  is the only proof, and a restart-mode pack install is the first thing that
  needs to know.

- **`WordVector` looks words up in real embeddings, not only the toy table.**
  The `backend` dropdown gained `glove-50d` — the actual 400,000-word GloVe
  table out of the `word-vectors` pack — and the four sentence-transformer
  encoders out of `sentence-embeddings`, beside the `demo-16d` vocabulary
  that still ships inline, still needs no download, and still makes
  `king - man + woman = queen` come out exact because its 59 words were
  written so that it would. That gap is the lesson: the same analogy is only
  approximate on real GloVe, and messier still through an encoder built for
  sentences rather than single words. Each option carries the download it
  needs, so an install without the pack sees it greyed out rather than
  finding out at run time, and the 400k-word text table is converted to an
  `.npz` once on install — ten seconds of parsing that no longer happens on
  every run. Two backend names from an early preview are retired: a graph
  still carrying `glove-100d` or `minilm-sentence-384d` gets a plain error
  naming the option to pick instead (`glove-50d`,
  `sentence-transformers/all-MiniLM-L6-v2`), because no download fixes a name
  that no longer exists.

- **`TextEmbedding`** — one dense vector per text from a real
  sentence-transformer, so texts that mean the same thing come back pointing
  the same way. This is the encoder semantic search and RAG are built on:
  embed the documents once, embed the question, compare. It takes a list
  (`texts`) or a single string (`text`, one text per line unless
  `split_lines` is off), reports progress and honours Stop between batches —
  keeping the rows it already has — and carries the `prefix` the e5 models
  were trained with (`query: ` / `passage: `). Its four models are the
  `sentence-embeddings` pack's, so the whole node is greyed out until that
  pack is installed, and two loaded encoders stay resident at a time, which
  is what comparing an English model against a multilingual one costs.

- **Sentence Similarity (zh-TW), a gallery example that runs on meaning
  rather than spelling.** Eight Traditional Chinese sentences in four pairs —
  weather, food, the stock market, machine learning, the last pair split
  across Chinese and English — encoded, ranked by `CosineSimilarity` and
  projected to 2D by `EmbeddingScatter`. Rank 2 is each sentence's partner
  though the two share few characters, and the zh/en pair shows the
  model aligning languages. Needs the `sentence-embeddings` pack; runs
  offline on CPU in a few seconds once it is there.

- **A retrieval chain on the canvas: six nodes that answer a question out of
  your own documents instead of out of the model's memory.**
  `DocumentLoader` reads every `.md` and `.txt` in a folder as
  `{text, source}` so a citation survives to the end, stripping the UTF-8
  byte-order mark Notepad writes rather than letting an invisible character
  ride into the first chunk, its embedding and the first citation;
  `TextChunker` cuts them into pieces small enough to embed (character
  windows, sentences or paragraphs, all capped by `chunk_size`) carrying
  the source and the character offsets, with `text[start_char:end_char]`
  guaranteed to be exactly the chunk; `VectorStore` stacks the vectors
  `TextEmbedding` produced into one `[N, D]` matrix with the chunk texts
  and their sources beside them, so a cosine search over the whole corpus
  is a single matrix multiply; `Retriever` scores a question against every
  row, keeps `top_k` and drops anything under `min_score`, printing the
  score of each hit that clears the floor; and `PromptBuilder` pastes the
  winners into a template that instructs the model to answer only from that
  context. `HFTextGenerate` closes the chain with Qwen2.5-0.5B-Instruct from
  the `rag` pack, applying the model's chat template and reporting progress
  token by token, and `LLMChat` is the drop-in alternative that sends the
  same prompt to a server. Only two boxes in the chain need a download, so
  the head of it runs on any install.

- **Two RAG gallery examples, and the corpus they read.** **RAG, fully
  local** (`examples/LLM/RAG-Local-Offline`) retrieves and generates on this
  machine, and needs two downloads rather than one: `qwen2.5-0.5b-instruct`
  from `rag` plus the `multilingual-e5-small` item of `sentence-embeddings`,
  because the pack dependency brings that pack's Python packages and not an
  encoder. **RAG with a chat API** (`examples/LLM/RAG-LLMChat-API`) is the
  same retrieval chain node for node with `LLMChat` in the last box, aimed
  at a local Ollama by default, so running both on one question compares
  generators and nothing else — a test asserts the shared half stays
  identical, and that no `SECRET` param is ever committed in the file. Both
  read `backend/data/samples/rag`: five short notes about CodefyUI and ML
  basics, each with an English and a Traditional Chinese half, so the
  examples run with no setup and a multilingual encoder has something to
  prove.

- **`CODEFYUI_PACK_NETWORK_TESTS=1` runs the pack-backed examples for real.**
  A faked encoder returns whatever the fake was written to return, so the
  suite that asks whether these graphs still DO what their cards claim runs
  against the downloaded models or not at all. It is opt-in twice over:
  the variable is the outer gate, and each test skips on its own if the exact
  model it needs is not in the cache. Nothing is downloaded either way.
  `test_rag_local_example_answers_for_real` joins it for the fully local RAG
  graph, asking twice — the encoder and the generator are separate downloads,
  and one being absent must not hide the other — then running the graph and
  asserting that the top three chunks all come from the two notes that contain
  the answer and that `02-nodes-and-edges.md` is among them, and that the
  generated answer is not empty.

- **An Optional Packs page in the docs**, English and Traditional Chinese
  (`docs/docs/usage/optional-packs.md`) — the catalog with sizes
  and licences, both ways to install one, where the files land per OS, what
  changes on the canvas, which of the four embedding models to pick, and what
  to do when a pack reports installed but will not import. It carries the RAG
  chain too: one line per node, the sample corpus, the e5 prefix rule, what
  CPU generation feels like, and what to try when generation is slow or the
  answer ignores the context.

- **The Package Center, on screen.** A panel that lists every optional pack
  with what is already on this machine, what a download would cost, and one
  button that changes it: per-model progress bars driven by the byte counts
  the long poll carries, a live install log beside them, a Cancel that stops a
  download mid-file, and a Remove that deletes one model and gives the disk
  back. It is a pure view of a store that lives above it, so closing the
  window — or opening a graph, or switching tabs — does not interrupt a
  two-gigabyte download, and a job started in another browser tab is adopted
  rather than duplicated. The GPU/accelerated-PyTorch pack gets a card of its
  own: it cannot be installed while the server is running, so instead of a
  button that would fail it names the detected card, the build this venv
  currently has, and the exact `cdui install --gpu` line to run, ready to
  copy. Reachable from Settings (with an at-a-glance "2 of 4 packs
  installed") and from the sidebar's Custom tab.

- **A dropdown says which of its options are one download away.** A SELECT
  whose options declare `option_packs` greys out exactly the ones that are not
  installed, suffixes each with the pack or model it needs, and puts an
  "Install pack" link under the field that opens the Package Center already
  scrolled to that pack. The value the node currently holds is never disabled
  — a `<select>` whose selected option is disabled has its selection dropped
  by the browser, which would silently rewrite a saved graph the moment its
  config panel opened — so it stays selectable and gets the warning instead.
  A node with a whole-pack requirement gets the same treatment as a banner
  above its parameters, which stay editable: a graph saved where the pack was
  installed still has to be readable where it is not.

- **Badges where the node is, not where the failure is.** A palette entry
  whose node needs a missing pack carries a "Needs pack" chip, and the node
  card on the canvas carries a `PACK` button in its header that opens the
  Package Center focused on what it needs. Everything above answers through
  one helper with one rule, and every unknown resolves to *available*: an
  unloaded catalog, a pack id this build has never heard of, and a server
  with no Package Center at all grey out nothing, because wrongly hiding a
  feature that works costs more than one clear error naming the pack.

- **A run that dies of a missing pack says so, and offers the fix.** The
  backend's `PackMissingError` becomes "This node needs the Word vectors
  pack. Install it from the Package Center." on the node and in the run log,
  and the failure toast carries an "Open Package Center" button that lands on
  the right card — rather than a Python exception naming a module the reader
  has no way to install.

- **The Package Center can now install the two things it could only ever
  print a command for: it restarts the server to do them.** A CUDA/ROCm
  PyTorch wheel replaces something the running server has already imported,
  and so does any pack whose live install stops at a resolver conflict —
  neither can happen underneath the interpreter serving the request, which is
  why both used to end in a line to paste into a terminal. A server started
  by `cdui start` now offers to do the install across the gap where it does
  not exist: it writes the job down (`<user data>/packs/pending_restart.json`),
  starts a detached `cdui packs-run-pending` helper, and shuts itself down;
  the helper waits for the process to go, installs into the venv, and starts
  the server again with exactly the arguments that `cdui start` was given, so
  the address the browser is still pointing at comes back. The GPU PyTorch
  card gains an **Install and restart** button with the terminal command kept
  underneath as the manual alternative, a live install stopped by a conflict
  gains a **Restart the server and install** retry on its banner, and the page
  is held behind a blocking "Server restarting" overlay until a *different*
  server process answers, at which point it reloads itself. The offer belongs
  to the server, not the browser: `GET /api/packs` carries
  `restart_available`, true only under `cdui start`, with the launcher it
  recorded still on disk and `CODEFYUI_ENABLE_RESTART_INSTALL` not set to `0`
  — a kill switch for a machine where the restart does not come back cleanly.
  It is refused, having written nothing down and installed nothing, while a
  graph is running or queued (the restart would take the run with it), while
  another install is running, and while another restart is already pending.
  Only the Python packages, or the torch wheel, are installed this way, never
  a model item — the helper runs from an interpreter with none of this app's
  downloader in it — so a pack's model files still arrive by an ordinary
  install afterwards.

- **An install nobody could watch still reports how it went.** The helper
  writes `<user data>/packs/last_restart_job.json` and keeps the installer's
  whole output in `<user data>/packs/logs/restart-<job>.log`, so the page that
  comes back from the automatic reload can toast "Server restarted. GPU
  PyTorch is ready." or the failure with its reason — and, when the record
  carried no reason at all, a second toast with the installer's last output,
  which is the only account of a subprocess that died with the old server.
  `cdui status` reads the same two files: a `Restart install` line naming the
  pack, saying *finishing* while the helper it recorded is still working and
  *abandoned* once it is not, and a `Last restart` line for an hour after one
  finished. A relaunch that itself failed leaves the install's own status
  alone — that is the field the panel reports — and adds `relaunch: failed`
  plus the log path on the end of the message, which is what makes
  `cdui status` show that line as failed even when the package installed
  cleanly. The overlay gives up in two ways rather than spinning
  forever — after thirty seconds in which the server never even stopped
  answering ("The server did not restart. Run this command, then reload:"),
  and after ten minutes — and both leave the command, when the server sent
  one, and a **Reload now** button. Free space on the volume the venv is on
  is checked before the install starts (3 GB for the torch wheel, 1 GB for a
  pack's Python packages), and a shortfall is recorded as a failed job that
  still brings the server back.

- **The disk `LMTokenizedDataset` quietly fills is now named, priced, and
  clearable.** It writes one packed token stream per distinct corpus,
  tokenizer, `seq_len`, `append_eos` and `max_tokens` — 8 bytes a token, so
  around 800 MB apiece for a 100M-token corpus — and nothing had ever
  evicted one, so sweeping `seq_len` over three values left three full
  copies of the same corpus behind with no command anywhere that would even
  say so. The node's description and its `cache_dir` parameter now carry
  that arithmetic, in both locales, and `cdui cache list` prints every
  derived cache with its entry count, its size and the directory it is in.
  `cdui cache prune` deletes those entries behind a `[y/N]` confirmation
  (`--older-than DAYS` spares anything written since; `--yes` skips the
  prompt and is required where there is no terminal to confirm at), and
  refuses outright while a background server is running, because a graph in
  it may be part-way through reading a block file. Both take
  `--project <dir>`, the flag the server was started with: project mode
  keeps the cache in `<dir>/assets/cache/`, and nothing exports that to a
  second terminal — without it the commands answered about
  `backend/data/cache`, `0 entries`, while the copies filling the disk sat
  in the project. What they cover is an allowlist of *derived* caches:
  downloaded models and assets live under a different root and cost
  bandwidth rather than CPU to replace, and run outputs, saved models and
  graphs cannot be rebuilt at all. The row that trips `max_tokens` reports
  its progress before stopping, instead of the bar ending one block short of
  where the run did. An automatic size cap was considered and deferred — an
  eviction policy that deletes a file somebody is three hours into
  re-tokenizing is a worse failure than a full disk they were told about in
  advance.

### Changed

- **`cdui start` hands the server the launcher that can start it again.**
  Nothing inside the server knows how it was launched, so `start` now exports
  `CODEFYUI_LAUNCHER` — the OUTER interpreter plus `scripts/dev.py`, as JSON
  so a Windows path with a space in it survives the round trip, and not the
  `cdui` shim, whose whole job is to find an interpreter and which a detached
  child would get a second chance to resolve differently — together with
  `CODEFYUI_RELAUNCH_ARGV`, the arguments this start was given. Those two are
  what make a restart-mode pack install possible at all; without them
  `restart_available` is false and the Package Center still prints the command
  to type, which remains the right answer for a `uvicorn app.main:app` somebody
  started by hand. `start` also learns about the claim file: while a restart
  install is *finishing* — the helper it recorded is alive, or the claim is
  under sixty seconds old with no helper pid stamped into it yet — it refuses
  to start a second server into the venv that helper is rewriting, reporting
  that a restart install is finishing and pointing at `cdui status`; once the
  helper is gone, or it never arrived and those sixty seconds have passed, the
  claim is *abandoned* and `start` deletes it and starts normally.
  And a server always comes back from a restart-mode install as a background
  daemon, even one started in the foreground with `cdui start -f`, because the
  helper that relaunches it has no console to hand over.

- **The Word Embedding Analogy example says what each backend teaches.** Its
  description explained the analogy on `demo-16d` and said nothing about the
  real thing; it now says the toy vocabulary is 59 words and makes the
  analogy exact by construction, and that `backend=glove-50d` swaps in
  400,000 real words, where queen still wins but other analogies go
  approximate — which is the point of running it twice. It is also short
  enough now that the gallery card stops cutting it off mid-word.

- **`TextEmbedding` counts as a slow node in the example test suite.**
  `_SLOW_NODE_TYPES` gains it, so the fast smoke suite validates the Sentence
  Similarity graph's shape without executing it: CI has no pack cache and
  would fail at the gate, and a machine that does have the pack would load
  half a gigabyte of weights inside a test that is supposed to be quick.

- **`HFTextGenerate` and `LLMChat` join it.** `_SLOW_NODE_TYPES` now covers
  the generation half of the chain as well, so the smoke suite validates
  both RAG graphs structurally and executes neither: one would read a
  gigabyte of Qwen2.5 weights and then decode on the CPU at a few tokens a
  second, and the other would open a socket to Ollama or to a hosted
  provider — a network round trip, a key CI does not have, and somebody's
  money.

- **The Package Center says each fact once, and cannot crowd or break its
  layout.** Parts that were each right on their own repeated one another once
  assembled: item rows are now one line with the licence inline; a card's
  footer is one action plus the selected size, and disappears once nothing is
  left to install; the RAG card names its dependency once; and the GPU card is
  one facts line, one control row, a one-line caption and a collapsed **Manual
  install command**. The activity title, the cancelled items and the overall
  percent now tell the truth, the stacked layout under 860 px keeps Cancel and
  Dismiss reachable, and a node names its missing pack once — banner over hint,
  header badge over param chip, shorter option suffix.

- **A read-only tab now refuses `api.graph.applyOperations` instead of
  accepting it** ([#341]). Every op in the batch comes back
  `{ ok: false, error: "tab is read-only" }` and nothing is written. Until
  now `readOnly` — set when a graph file was written by a newer CodefyUI than
  this one — stopped Save and stopped the editor's own structural actions,
  but the plugin write path never consulted it, so a plugin could edit a
  document this build had already said it does not fully understand. This is
  the only behaviour an installed plugin can notice in apiVersion 5.

- **A plugin's batch lands as one write, and takes the canvas state that
  depends on it with it** ([#341]). `api.graph.applyOperations` set the nodes
  and then set the edges, so a subscriber woken between the two saw a graph
  whose edges named nodes that were not there yet; it is now the same single
  commit the workspace path uses, writing nodes, edges and the top-level
  segment overlays together. That commit also clears a detail modal or a
  canvas selection naming a node the batch removed — otherwise an undo
  restoring the node popped the modal back open by itself — and drops a
  segment highlight pointing at an overlay that is no longer in the list.

- **Contributors are credited permanently and owe no royalty** ([#266]).
  Every place the licensing story is told now states the maintainer's
  contributor-terms ruling: contributors keep their copyright and their credit,
  the inbound dual-license grant is voluntary and royalty-free, so no royalty or
  revenue share is owed when a commercial license is sold, and a contributor who
  considers a contribution outstanding can discuss recognition or separate terms
  with the maintainers. Anything beyond those defaults needs explicit written
  agreement.

### Removed

- **`Conv2dKernel` is retired; `Conv2dExplicit` picks its own kernel**
  ([#362], contributed by [@oyea0801]). Applying one textbook filter used to
  take two nodes and an edge — `Conv2dKernel` emitted a 3x3 matrix and
  `Conv2dExplicit` convolved with it. Nothing else in the registry consumed a
  kernel, so the split bought nothing and cost canvas in the one lesson whose
  point is "look what this matrix does to an image". `Conv2dExplicit` now takes
  a single `tensor` input and a `preset` param (EdgeDetection3x3 / Sharpen3x3 /
  VerticalEdge3x3, or `Custom` with a hand-authored NxN grid), reading in the
  order the decision is made: which filter, then how it is swept. The
  convolution itself is unchanged — still depthwise with `groups=C` — and the
  weight is now built on the input's device from the start, since the engine
  aligns what arrives on a wire but cannot see what a node conjures inside
  `execute` ([#359]).

  **Breaking.** A saved graph containing `Conv2dKernel`, or an edge into
  `Conv2dExplicit`'s `kernel` port, still opens on the canvas and keeps its
  param values, but is stopped at Run by `validate_graph` with
  `Unknown node type: Conv2dKernel` / `Invalid input port 'kernel' on
  Conv2dExplicit`. Delete the `Conv2dKernel` node and pick the filter on
  `Conv2dExplicit` instead. No example, plugin or gallery graph here or in
  CodefyUI-Examples / CodefyUI-Plugin-Official / CodefyUI-Self-Learning used
  either node, so only user-authored graphs are affected; this repository has
  no node-type migration or alias facility, and one was not built for a single
  node.

### Fixed

- **The engine puts a node's inputs on the device that node runs on**
  ([#359]). `ExecutionContext.device` promised one device for a whole run and
  enforced half of it: `StatefulModuleMixin` moved every layer module
  centrally, while getting the *tensors* there was left to each node — and
  ten of the fourteen nodes that build a tensor from nothing never learned
  it. On a CPU-only machine the two halves cannot disagree, so the gap was
  invisible during development and showed up only on someone else's GPU:
  this repo's own `server.log` has two graphs dying of it, one fixed inside
  `PolicyRollout` by [#347] and the identical failure back the next day
  through `Conv2d`. Alignment now happens in `graph_engine.invoke_node`, the
  single function every node call goes through, so it covers plugin nodes and
  a teacher's custom node as well as the builtin set. Modules are left alone
  deliberately — `nn.Module.to()` is in-place, and relocating a model handed
  across a wire would flip weights out from under the node that owns it — as
  are datasets, DataLoaders and environments, so a dataset stays lazy.
- **A node whose work is host-side is no longer dragged onto the GPU**
  ([#359]). Aligning inputs is wrong for a node that hands them straight to
  numpy, sklearn or matplotlib, because `Tensor.numpy()` raises on anything
  but the CPU. Those nodes declare `align_inputs = False`, alongside
  `cacheable`; `TrainTestSplit` is the builtin case, and without it nine of
  the forty-one shipped example graphs — `Supervised-Learning-101` among them
  — stopped running the moment a device was selected. `Map` opts out for a
  different reason: aligning a LIST port would copy the whole collection
  on-device before the first body node ran, when the point of iterating it is
  that only one element is resident at a time.
- **Relocating a value no longer changes what it is** ([#359]). Moving a
  tensor across devices used to cost a single-field namedtuple its contents
  (`B(x=tensor)` came back `B(x=[tensor])`, silently, because calling the type
  with one list *succeeds* there), a `state_dict()` its `OrderedDict` type and
  the `_metadata` `load_state_dict` reads, a `defaultdict` its factory, and an
  `nn.Parameter` both its class and its leaf-ness — so `SGD([t])` answered
  "can't optimize a non-leaf Tensor". A container whose contents are already
  in place now comes back as the *same object*, which is what keeps a no-op
  alignment from breaking the in-place-mutation contract `PythonScript`
  documents. Tensors inside a `set` are aligned too, and the walk is
  depth-capped and cycle-guarded, because it runs inside the node's own `try`
  where a `RecursionError` would be reported as the node failing.
- **A node pinned to one device gets its weights and its inputs there**
  ([#359]). `get_or_build_module` placed the module by the run's device while
  the engine aligned inputs by the node's own `device` param, so pinning a
  stateful node produced a "must be on the same device" raise from the one
  node that had asked for something specific. Both read the pin through
  `node_target_device` now — which also stops a plugin whose `device` param
  means a serial port or a camera index from pulling every input off the
  accelerator, by requiring the node to actually declare the param and the
  value to actually name a device.
- **The startup device is the one you chose, not the best one present**
  ([#359]). The frontend adopted the backend's best available device at
  startup for anyone who had never opened Settings ([#235]). That made the run
  device a property of the hardware rather than of a decision, and a run that
  moves to a GPU on its own is a run whose failure modes nobody asked for. CPU
  is the baseline again and an accelerator is opt-in; the trade is
  discoverability, which the device dropdown in Settings currently carries
  alone. Note that an exported graph is unaffected: `python graph.py` still
  defaults to `--device auto`, and the docs now say so.

- **Two nodes reading different ports of the same upstream no longer share one
  cache entry** ([#360]). Running CF201 a second time drew the *same* picture in
  both `Visualize` nodes hanging off a `Split` — vertical edges where the
  horizontal-edge map belonged — and reported both as `cached`. The execution
  cache key was built from the *source node ids* of the incoming edges and
  nothing else, so `Split.chunk_0` and `Split.chunk_1` contributed the identical
  `split` key: two same-typed, same-param siblings hashed to one entry, and
  whichever executed first became the answer for both. `compute_key` then
  `sorted()` those ids, which erased input-port order too, so
  `MatMul(a=A, b=B)` and `MatMul(a=B, b=A)` collided as well — that one returned
  each other's numbers on every re-run, silently and with no error. Each entry
  now names its whole edge (target handle, source handle, source key) via the
  new `ExecutionCache.upstream_ref`, so the sort still normalises the order
  edges are listed in while the ports stay part of the identity. Cold runs were
  always correct; only re-runs were wrong, which is why this survived so long.

- **A typed failure keeps its type on the way to the browser.** `node_status`
  error frames now carry `error_type`, the exception's class name, which the
  engine had recorded and the run service then dropped. Every rule that maps a
  raw Python exception into a sentence a beginner can act on keys off that
  field — the missing-pack sentence with its "Open Package Center" button, and
  the pre-existing `KeyError` ("this node needs an input on `<port>`") and
  `ValueError` rules — so all of them were unreachable outside DEBUG, where a
  traceback happens to name the class in its last line. The message itself
  never carried it: `str(KeyError('tensor'))` is just `"'tensor'"`.
- **Things the LLM nodes and the docs were saying wrong.** A `TextEmbedding`
  param honoured the floor the editor declares and ignored the ceiling, so a
  hand-edited `max_seq_length: 99999` was written straight onto a process-wide
  cached encoder. An encoder with nothing to embed — a `WordVector` whose
  `words` box is empty — arrived at `CosineSimilarity` as a 0-width tensor and
  was reported as "queries D=0, keys D=384", a true sentence about a node the
  learner had not touched; the message now names that empty input, or an
  encoder stopped before its first batch, instead of the width mismatch
  it used to report. `LLMChat` returned an empty string with nothing
  anywhere to say that a reasoning model had spent the whole `max_tokens`
  budget on hidden thinking. The Teaching Inspector's `normalize` step showed
  the same rows as `encode` under a description promising a transformation; the
  encoder normalises inside the forward pass, so the step now says so and
  carries the mean row length that proves it. A `LIST` port summary cuts each
  string at the same 200 characters a `STRING` port has always been cut at,
  so a `DocumentLoader.texts` port stops putting whole documents into
  every `node_status` frame — 26 KB for the five bundled RAG samples, megabytes
  for a real folder, at which point the entry was elided wholesale and the
  learner saw nothing at all. `error_type` now survives the last-resort elision
  marker as well as the frame above it. And a GloVe `.gz` stamped in the future
  — clock skew, an archive restored with its own timestamps — no longer leaves
  every freshly converted table looking stale, which had `load_glove_50d`
  silently re-parsing 400,000 lines on every graph run. In the docs: the
  README's node table summed to 110 against its own "152 Built-in Nodes"
  headline four lines from the top of the file and had no VLA row at all, and
  now carries the registry's own figures with a test that fails the moment any
  of the three node tables drifts from it; the zh-TW examples gallery caught up
  with the English one, which itself was missing **Train a VLA on PushWorld**;
  and `installation.md` stopped quoting `nodes_loaded: 94`.

- **Paging through `GET /api/apps/{slug}/runs` no longer drops every run that
  shares a timestamp with the cursor** ([#372]). The `before` cursor carried
  the previous page's own `created_at` into `AND created_at < ?`, so a page
  boundary landing inside a group of runs recorded in the same microsecond
  tick excluded that whole group — including the runs the client had not seen
  yet. Two invokes in quick succession share a tick often enough that this
  endpoint's own test hit it about one run in five, and the affected rows were
  unreachable through the API entirely: no page ever returned them. The list
  now takes a composite keyset cursor, `before` plus `before_id`, which are
  the `created_at` and `run_id` of the last row of the previous page and name
  one row in the `created_at DESC, rowid DESC` ordering [#371] settled. An
  anchor that no longer resolves — pruned by retention, or belonging to
  another app — degrades to the old `created_at < ?`, which stays exact for
  the retention case because retention deletes a timestamp whole. `before`
  alone still works for clients written against the earlier contract and keeps
  its original meaning; `before_id` without `before` is a 422.

- **A development venv built from the lock could not stop a model download
  mid-file.** The Package Center's cancel path reaches for a private
  `huggingface_hub` hook that first appears in 1.19, while `uv.lock` pinned
  1.10.1 — CI resolved fresh and never noticed, but every `uv sync` venv
  lacked the hook and three tests failed there. `pyproject.toml` now floors
  `huggingface_hub` at 1.19 and `hf_xet` at 1.5.1, the lock moves to 1.29.0
  and 1.6.0, and a missing hook fails exactly one loud guard test rather
  than three ([#386]). One test walked every callable reachable from the
  script sandbox and, from Python 3.13 on, reached `collections.abc.ABCMeta`
  — a metaclass, which constructs classes and opens no files; the walk skips
  metaclasses now, verified on 3.11 and on a real 3.14 venv ([#387]).

- **A follow-up pass over the Package Center installer and its launcher**
  ([#380]). The catalog now validates what its tests had only assumed; the
  byte meter cannot freeze a bar or pass 100%; an asset's sentinel is
  re-checked against its catalog entry; and an interrupted asset download
  takes its `.part` file with it rather than leave behind 69 MB nothing
  counts and nothing removes. A late event from a finished job no longer
  stamps a step on the next one, a claim stamped in the future cannot wedge
  a restart, a helper's pid stamp survives a concurrent read on Windows, and
  a claim from another checkout is refused but left alone. An interrupted
  helper waits for the old server before relaunching, a crash in it keeps its
  own message, `cdui update` and `cdui dev` stand down while a restart
  install is finishing, and two `cdui packs` prompts stop misreporting.

- **Five student-visible canvas and gallery fixes.** The exported light-theme
  diagram drew its `DATASET` and `TRANSFORM` wires in two ambers of identical
  lightness, unreadable to a dichromat; `dataset` and `string` move to darker
  ambers and the contrast gate now runs its hue-drift and lightness rules over
  the type colours too, so the class stays caught ([#323]). A graph saved
  before the amber change drew its `TRANSFORM` wires in the old hex beside
  new-amber port dots; a one-time migration on load rewrites a stroke that
  matches a known stale hex for the data type the edge still derives to
  ([#325]). Opening a document clears the previous document's selection,
  modal targets, dirty marks, output summaries and last run, so a new graph
  that reuses a node id no longer shows the old graph's state ([#337]). The
  canvas gallery card shows the whole example description on hover, and a
  test now holds every heavy example to naming its GPU, download, pack or
  network requirement inside the first 80 characters the card shows
  ([#305]). The viewer-dialog `expanded` flags were NOT lifted into the
  store: all six open a portal modal, and restoring one after viewport
  culling would reopen it by itself, so #324 stays open with the real fix
  recorded there.

- **A renamed node keeps its name through save and reload** ([#342]). The
  reader has always looked for `data.label` and the writer never wrote it, so
  renaming a node in the editor lasted exactly as long as the session and
  `getGraph()` never saw it at all. The serializer now writes `label`
  whenever it differs from the node's type, which is precisely what the
  reader falls back to — so a graph nobody has renamed anything in still
  serializes byte-for-byte as before. Start needed one line more: its branch
  of the reader hardcoded `Start` rather than reading the key, which was
  harmless only while nothing wrote it.
- **…and keeps it when it is collapsed into a block** ([#400]). The serializer
  that writes a node INTO a block never learned the rule above, so collapsing
  a renamed node reverted it to its type name — permanently, because the
  original node is gone and the definition is the only record of the name
  left. The inner writer now follows the same rule clause for clause, and both
  readers of a definition — entering a block, expanding one — already restore
  the key. A block nobody has renamed anything inside still serializes
  byte-for-byte as before.
- **Typing in a note can be undone** ([#400]). `updateNoteData` pushed no undo
  snapshot, so a note's text was the one thing a user could write onto a graph
  and not take back — while the same edit made by a plugin's `update_note`
  could be. Every caller commits at a boundary (blurring the note, picking a
  colour from the context menu, choosing an image), never per keystroke, so
  one snapshot is one undo step per finished edit. An edit that changes
  nothing records none: blurring a note commits whether or not anything was
  typed, and an undo step that restores the state you were already in would
  push real history off a capped stack.
- **The Delete key prunes the segment overlays naming the node it deleted**
  ([#341]). The context menu's Delete already did; React Flow's Delete key
  goes through a different path that unbound notes and closed modals but left
  the segments alone. A segment whose head or tail is gone can never resolve
  a path, so it drew nothing on the canvas while staying in the tab — and
  getting written to the file on the next save.
- **A discarded `atomic` batch reports the graph that is still there, and the
  v5 reference stops overstating two more things** ([#396]). `node_count` and
  `edge_count` were built from the reducer outcome, so a three-op atomic batch
  with one failure answered `node_count = tab + 2` for a tab it had just
  committed nothing to — a plugin logging the counts was told the size of a
  graph that no longer exists anywhere. Every return that writes nothing now
  reports the tab as it stands, which is what the four conflict refusals
  already did. Two documentation claims go with it: `origin` is stamped on
  BOTH plugin write paths, not only `workspace.applyOperations` — they share
  one commit — so a plugin filtering on it can ignore its own legacy writes
  too, now pinned by a test; and `OpResult.node_id` comes from the ops that
  create or edit a node, not from "every op that names one", `remove_node`
  being the op that names one and returns none.

- **Four gallery examples stop teaching the wrong thing** ([#369]).
  `DQN-Atari-RL` and `PPO-Robotics-RL` each fed `optimizer-1.model` from two
  places — the agent's own `model` output and a `SequentialModel` sitting off to
  one side. The engine resolves a doubled input port by last-writer-wins and
  says nothing, so a Deep-Q-Network example may well have been handing its
  optimizer a detached feed-forward stack instead of the DQN: it validated, it
  ran, it printed plausible numbers. The duplicate edges are gone, the
  Mixture-of-Experts example shows its mixture, and four descriptions that
  described something other than the graph beneath them were corrected.

- **The kernel grid writes back the shape it is showing** ([#365], [#366],
  [#367]). `TensorGridEditor` reshaped the value for display and stopped there,
  so raising `Conv2dExplicit`'s `kernel_size` from 3 to 5 drew a filled 5x5 grid
  over a param still holding 9 numbers and the run failed with "`weights` has 9
  elements but kernel_size=5 expects 25". The reshape is now committed through
  `onChange`; widening pads with zeros and keeps the numbers already typed. The
  C1-3 kernel-effects example gets the figure it was demonstrating with, and
  `Conv2dExplicit` gets its zh-TW entry.

### Internal

- **Three apiVersion 5 guards passed even when the thing they guarded was
  broken** ([#398]). All three came with the workspace work above, and all
  three had the same shape: the assertion was real, and what it pointed at
  was not.

  `workspace.onChanged` fans a transition out as added tabs, then document
  changes, then the activation, then closes — an order a consumer relies on
  to process a batch in one pass. It was only ever asserted ACROSS
  transitions, one event in each, so reversing the four loops that build the
  batch left the suite green. It is now pinned against a single transition
  that does all four at once.

  The transient-tab reload case restated the reader's "fall back to the first
  record" rule inside the test instead of calling the readers, so a
  regression in either real one would have failed nothing. It now drives the
  autosave for real and asks both tiers that have to survive an active tab
  which was never persisted: `loadTabs` for localStorage and `readSnapshot`
  for IndexedDB.

  And the cross-side check on `WorkspaceSnapshot` used `Exclude` to isolate
  the `{ error: 'unknown_tab' }` branch — which isolates it by dropping the
  graph-bearing branch, so a host-only field added next to `graph` was
  compared against nothing. Both branches are now compared member for member
  through a distributive omit: `Omit` applied to each union member
  separately, which plain `Omit` cannot do, because `keyof` a union is the
  intersection of its branches' keys and collapses this one to `{}`.

## [2.4.1] — 2026-08-22

Four fixes that landed on `main` in the hours after 2.4.0, and nothing else:
one that stopped the Windows installer at its very first step, three on the
canvas.

### Fixed

- **The Windows installer no longer gives up when winget's `msstore` source is
  unreachable** ([#354], contributed by [@oyea0801]). On some machines — school
  computer labs, corporate networks — `msstore` fails certificate pinning with
  `0x8a15005e`, typically because a proxy or antivirus performs TLS
  interception, or because App Installer is too old for Microsoft's rotated
  certificates. `Git.Git` was sitting in the working `winget` source the whole
  time, but with no `--source` passed, winget called the partial source failure
  an ambiguous result and exited non-zero — and the installer stopped there, at
  step one. The install call now pins `--source winget`, which skips `msstore`
  entirely. For a machine where winget is absent or its own source is also
  unreachable, a new portable-Git fallback extracts Git for Windows' PortableGit
  into `%LOCALAPPDATA%\CodefyUI\PortableGit` and puts it on the user PATH — no
  administrator rights, no winget involvement. It downloads over the Windows
  certificate store, so an inspection proxy whose root CA is already on the lab
  image does not break it.

- **A media port shows its picture or its clip, not its base64 or its `repr`**
  ([#355], contributed by [@oyea0801]). Double-clicking a Visualize node and
  opening Outputs showed its `image` port as a wall of base64 text, seconds
  after the same picture had rendered correctly in the execution log; VideoWrite's
  `video` port had the same problem dressed as a Python dict `repr`. The
  declarations were right and the backend was already sending both — the rows
  were reading the wrong source. `/api/execution/outputs` truncates every string
  at 4000 characters and a matplotlib loss curve is ~34 600 base64 characters,
  so the captured value was not merely ugly, it was a fragment that decodes to
  nothing; a video value is a reference dict the endpoint can only describe as a
  `repr`. The rows now read the media from the tab's log, where the `node_status`
  entry already names the port it came from, and render the picture or the clip
  in place of the captured value. It works with *Record outputs* off, too, when
  the port fetches have nothing at all. No backend change — the data was already
  on the wire and already correct.

- **The quick-add palette is dismissable by click and by Escape** ([#356],
  contributed by [@oyea0801]). Double-clicking the canvas opens the quick node
  search. Clicking the canvas to dismiss it did nothing, and after one such
  click Escape stopped working too, leaving a palette on screen with no way out
  at all. One root cause wearing two hats: React Flow's pane is panned by
  d3-zoom, whose mousedown handler calls `stopImmediatePropagation` so it can own
  the drag, so the event died at the pane and the bubble-phase outside-click
  listener never fired — which is why the palette closed for a click on the
  toolbar but not on the canvas, the first place anyone dismissing it clicks.
  Escape was the downstream consequence: it lived on the input's own
  `onKeyDown`, and the click had blurred the input. Both listeners now sit on
  the document, the pointer one in the capture phase, which reaches the document
  before the pane's own handler runs.

- **Connection handles are big enough to hit on the first try** ([#357],
  contributed by [@latteine1217]). A port dot was 10px across with a 2px ring in
  `--surface-raised`, the same colour as the node card behind it, so only a 6px
  core ever read as the dot — on a projector, in front of a class, a target
  teachers miss. The dot is now 17px with a 13px visible core, and every handle
  carries a transparent 20px press ring so the target can outgrow the dot
  without the diagram gaining weight; port rows go from 4px to 8px of vertical
  padding, because at the old 24px row pitch those rings overlap and
  neighbouring ports steal each other's presses. The Start and trigger diamonds
  come *down*, from 12px and 14px to 13px: rotating a square 45° stretches its
  widest span to 1.41× its side, and its ring is `--text-primary`, part of the
  shape rather than camouflage, so at nominally similar numbers the diamond read
  about five times heavier than the dot. Measured in the running app the two are
  now 169px² against 133px². Handle geometry lives in three tokens, which
  PresetNode and the layers-editor nodes read as well, instead of six inline
  copies.

## [2.4.0] — 2026-08-22

### Added

- **Load now asks where the graph should land, and its list can be searched**
  ([#352]). The Load menu opens on two destinations instead of straight onto
  the list of saved graphs. *Load into this canvas tab* replaces what is on the
  canvas and binds the tab to nothing, so the next Save asks where it should go;
  *Load and save* is the load this menu has always performed, which adopts the
  file so Save writes straight back over it. The two were one action before,
  which meant opening a saved graph to look at it silently took over where the
  tab saves — and since a Save in project mode overwrites the bound file in
  place with no prompt, the graph you opened was the graph you overwrote.
  Because the unbound path replaces live work, it confirms first; an empty
  canvas has nothing to lose, so it does not ask. Each destination opens the
  same flyout beside it: a search box over the saved graphs, matching the file
  name as well as the label, and switching destination neither refetches the
  list nor throws away what has been typed.

### Fixed

- **A long list of saved graphs is reachable again** ([#352]). The list rendered
  straight into the shared menu panel, which clips at `overflow: hidden` under
  no height cap at all — so past a screenful of saved graphs, every row below
  the fold could be neither scrolled to nor clicked, on an install with 64 of
  them. The list now lives in the flyout above, which scrolls.

## [2.3.0] — 2026-08-21

### Added

- **`cdui plugin sync` — one command to catch up on built-in packs, and an
  uninstall that is finally remembered** ([#175]). A built-in pack is activated
  by a lockfile entry, and an update never writes one. So a release that *adds*
  a pack — `stats` did — puts its files on every machine and loads them on
  none: the nodes are installable and invisible at the same time, a class
  follows the update instructions, the new chapter's palette is empty, and the
  only cure was typing an id list nobody knew existed. `cdui plugin sync`
  installs every built-in pack this install has made no decision about, with
  `--dry-run` to just list them, `--yes` for scripts and classroom images, and
  `--prune` to drop lockfile entries for packs that no longer ship (which
  discovery had been skipping in silence). Failures are per pack: one pack whose
  `python_deps` will not download on a school network reports and the rest still
  install, because a batch that aborts on the first failure is a batch nobody
  can use offline.

  Two shapes were rejected on the way here, and the reason is the same one:
  syncing at startup, and prompting during `cdui update`, both activate code the
  user never asked for because a release shipped it. That is a consent decision,
  so it stays a verb they type. Which exposed the real bug — `uninstall` popped
  the lockfile entry outright, making "this install has never heard of the pack"
  and "the user threw it away" the same state, and those are precisely the two
  states a catch-up command has to tell apart. Uninstalling a built-in pack now
  leaves a **tombstone** (a `removed` map beside `plugins`, so every existing
  reader of `plugins` keeps its exact meaning), `sync` names it as skipped
  rather than re-installing it, the `cdui start` and `cdui plugin list` notices
  stop nagging about it, and installing the pack by name clears the record. A
  lockfile written before this field loads unchanged; only built-in packs are
  tombstoned, since they are the only ones sync could ever put back uninvited.

- **Plugin apiVersion 4: `api.graph.getView()` — a plugin can now tell which
  level of the graph the user is looking at** ([#200] item 7). A graph nests, and
  entering a block swaps its insides onto the one canvas. `getGraph()` has always
  flattened that and answered with the whole graph; `applyOperations()` has always
  written to the canvas in front of the user. Both are defensible, but a plugin
  had no way to tell the two apart, so a batch issued while a block happened to be
  open landed inside the block — `clear_graph` emptied the block instead of the
  graph — and nothing in the API said so. `getView()` returns `{ depth, path,
  atTopLevel }`, read-only and live, so a plugin can refuse, warn, or wait
  instead of writing blind, and the write rule is now documented API rather than
  an accident. Purely additive: nothing about where writes land changed, no
  installed plugin needs a line, and `apiVersion` is how you feature-check
  (`api.apiVersion >= 4`). The apiVersion 3 contract is now frozen under test
  too, the same way v2 already was.

- **A language model can now be pretrained on the canvas** ([#289], [#290],
  [#291]). Seven LLM nodes close the gap epic [#292] named: the catalog could
  describe a transformer but had no path from raw text to trained weights, so
  the only way to train a decoder was to leave CodefyUI.

  `CausalLMModel` is a pre-LN GPT-style decoder — learned/sinusoidal/RoPE
  positions, LayerNorm or RMSNorm, optional weight tying and gradient
  checkpointing — whose forward is `input_ids (B, T) -> logits (B, T, V)`, so
  `Optimizer`, `TrainingLoop`, `CheckpointSaver` and `ModelSaver` need to know
  nothing about language models. Its defaults build 203,668,480 parameters.
  `LMCrossEntropyLoss` flattens the batch and time axes before
  `F.cross_entropy` — deliberately *not* a subclass of `nn.CrossEntropyLoss`,
  because `TrainingLoop`'s classification gate would then have run
  `argmax(dim=1)` over the time axis and reported a meaningless accuracy that
  early stopping can be asked to monitor.

  Data comes in through `TextCorpusDataset` (text rows from the Hugging Face
  Hub or a local `.txt`) and `LMTokenizedDataset`, which concatenates every
  document into one token stream and cuts fixed-length blocks whose labels are
  the inputs shifted by one — no padding, and a disk cache keyed on everything
  that changes the stream, because tokenising a real corpus is minutes that
  produce the same bytes every time. `LMTokenizer` supplies one tokenizer
  object to every node that needs one, over a duck-typed `ANY` port
  (`encode`/`decode`/`eos_id`/`vocab_size`) rather than a new wire type.

  `PerplexityEvaluate` answers the question `EvaluateModel` cannot: a language
  model is wrong most of the time and should be, so it is scored on the
  probability it put on the token that actually came next. The mean is
  token-weighted, so the number does not move when `batch_size` does.
  `TextGenerate` samples text with temperature / top-k / top-p, slides the
  context window past `max_seq_len`, and draws on the CPU so one seed gives
  the same text on a laptop and on a GPU box.

  A new example, **Train a Causal LM on TinyStories**
  (`examples/LLM/TrainCausalLM-TinyStories`), wires the whole chain up at bf16
  with an effective batch of 32 sequences, then scores a held-out split and
  writes a sample. It ships with a `README.md` carrying the recipe, both token
  budgets and the memory levers, because the card cannot: the canvas gallery
  truncates a description at 80 characters and shows no tooltip, so the card
  leads with the only two facts that decide whether the graph can run at all —
  a 16 GB GPU, and one first-run download. A test asserts those two survive
  that truncation, and a second asserts every number the README quotes is
  still derivable from the graph's params — each of them is a relationship
  between two nodes, which is exactly what graph validation cannot see.

- **The optimizer and loss applicability tables are now checked against the
  installed torch** ([#189]). `#134` declares which algorithm accepts which
  hyperparameter rather than inferring it from `inspect.signature`, because
  inferring it would forward `eps` to Adagrad — whose torch default is 1e-10
  against the Adam family's 1e-8 — and silently retune every existing Adagrad
  graph. The cost of declaring is that the table can stop describing torch
  without anything saying so. Two tests per node close that: one asserts each
  declared set still equals "accepts it *and* agrees with our default", the
  other fails when any new keyword appears in a torch signature. Neither
  forwards anything automatically.

- **OOM crossed with determinism** ([#193]). Both paths reach for
  process-global state and their interaction had no test. Two now pin it: OOM
  recovery runs *inside* the determinism scope, and an OOM unwinds that scope
  rather than stranding it.

- **A vision-language-action policy can now be trained, evaluated and watched
  on the canvas** ([#311], [#312]). Five nodes in a new `VLA` category close
  the wave epic [#309] scoped: the catalog could build a transformer and,
  since the LLM wave, train a decoder — but there was no environment to act
  in, no demonstrations to clone and no closed-loop number to report, so the
  loop every VLA paper is built around had to happen outside CodefyUI.

  `PushWorldEnv` is that environment, and it installs nothing. A white agent
  disc, one to four coloured pucks and one or two coloured ring targets on a
  96px canvas, all of it pure torch: dynamics are circle-overlap resolution,
  rendering is anti-aliased distance fields on a cached meshgrid, and there
  is no pygame, no pymunk and no gymnasium behind any of it. Every episode
  carries an instruction of the form `push the {color} puck to the {color}
  target`, and that sentence is load-bearing by construction — from
  `n_distractors: 1` upward there are two targets and at least two pucks with
  the colours freshly shuffled per episode, so nothing in the pixels says
  which puck or which target is the goal. What travels on the wire is a
  factory rather than a live episode, so `(seed, config)` reproduces an
  episode tensor-exactly and two consumers can draw from disjoint seed
  streams without coordinating.

  `PushWorldDemos` rolls a scripted expert through it — approach the point
  behind the puck, orbit if caught on the wrong side, then push through it,
  recomputed every step so it self-corrects, and pinned in the suite at 99 of
  100 seeds solved, in under 40 steps on average across the ones it solves —
  and emits behavior-cloning samples shaped `((image, instruction bytes,
  action chunk), action chunk)`. The chunk rides inside `data` as well as the
  target so a flow-matching model can noise it inside `forward` while
  `TrainingLoop`'s contract stays untouched; instructions are UTF-8 bytes
  zero-padded to 48, because at this scale a 256-row byte embedding is the
  whole language stack and BPE would buy a 50k-row table. `demo_noise`
  defaults to 0.5 and is DART rather than decoration: with probability one
  half per step the action *executed* in the environment is perturbed while
  the recorded label stays the expert's, because pure on-trajectory
  demonstrations contain no recovery states and a cloned policy that drifts
  one pixel off the manifold has never seen the situation it is now in. The
  prototype measured that as 4% closed-loop success trained clean against 24%
  with noise 0.5, everything else equal, before any architecture change. The
  held-out split runs on a seed stream offset by 1,000,000 so it can never
  share an episode with training at any `episodes` value, and `demo_video`
  hands the first few episodes straight to `VideoWrite`.

  `VLAModel` is the policy: a vision stem and a 256-row byte embedding of the
  instruction feed a pre-LN bidirectional trunk over `[vision; text]` tokens,
  and an action expert — self-attention over chunk queries, cross-attention
  into the trunk — predicts H actions at once, 3,339,938 parameters at the
  defaults. `head_type` is the research knob the node is shaped around:
  `flow_matching` is the pi0 / SmolVLA family (noise the chunk, learn the
  velocity field, Euler-integrate `flow_steps` at inference), `regression` is
  direct MSE behavior cloning, and the trunk, the data and every other knob
  are held fixed across the two, so the dominant continuous-action paradigms
  can be compared instead of argued about.

  The loss comes out of a port. A flow head trains on the residual `v_pred -
  v_target` against zero, a regression head on MSE against the chunk, and a
  generic loss node wired to the wrong head would train the wrong objective
  with nothing anywhere reporting it — so there is no separate VLA loss node
  to mismatch. `VLAModel` emits the mode-matched `loss_fn` on an output port
  beside the model, and the mistake cannot be built. (The issue sketched a
  standalone `VLALoss`; the deviation is deliberate and recorded on [#312].)
  The emitted loss reduces in float32 so bf16 autocast cannot degrade it, and
  is deliberately not an `nn.CrossEntropyLoss` subclass, for the same reason
  `LMCrossEntropyLoss` is not: `TrainingLoop`'s classification gate keys on
  that `isinstance`.

  Evaluation arrives in both halves the literature reports. `VLARollout` runs
  fresh episodes from a seed stream offset by 2,000,000 — so a default-wired
  graph never evaluates on initial states it trained on — and reports
  closed-loop `success_rate`, mean episode length, a per-episode text report,
  per-episode metric series, and the rollout frames bordered green or red by
  outcome, ready for `VideoWrite`. Two of its params are experiments rather
  than settings. `execute_k` is the receding horizon (predict H, execute k,
  re-plan): measured on one trained policy at 46% for k=2, 34% for k=4 and
  20% for the full chunk of 8 — the open-loop compounding-error curve as a
  single knob. `instruction_mode: swapped` hands the policy a distractor
  puck's colour instead of the real goal's, where a pixels-only policy scores
  exactly what it scored before and a language-reading one collapses (46% to
  2% on the same prototype policy). `VLAActionEval` is the fast complement —
  chunk MSE against the expert over the held-out demos, seconds rather than
  minutes and deterministic per seed — and a low action MSE beside a low
  success rate is precisely the compounding-error signature that `demo_noise`
  and `execute_k` exist to manage.

  A new example, **Train a VLA on PushWorld**
  (`examples/VLA/TrainVLA-PushWorld`), ships the wave's acceptance graph as a
  one-click start ([#332]): 13 nodes carrying 2,400 DART-noised demonstration
  episodes into a 3.3M-parameter regression-head policy, AdamW at 1e-3 under
  a `warmup_cosine` schedule stepped per optimizer step, 110 epochs, then
  closed-loop rollout, open-loop MSE and two `VideoWrite` artifacts that play
  inline in the editor. Reported from an RTX 4080 run of about 56 minutes
  under 3 GB of VRAM: `success_rate` 0.967 (29 of 30), mean 45.6 steps of a
  120-step budget, held-out action MSE 0.588 — and 0.033 (1 of 30) with the
  instruction swapped and the weights unchanged, which is the row the example
  exists for. The `README.md` beside the graph carries the recipe, the
  ablation playbook and a scale-down configuration, because the card cannot:
  the gallery truncates a description at 80 characters, so this one leads
  with the GPU and the hour.

  One claim in that node set was corrected against a controlled experiment
  before any of it shipped ([#338]). `vision_stem` was written describing the
  conv stem as the better one and citing the "early convolutions help
  transformers see" result, an attribution taken from prototype notes in
  which the stem and the dataset size had changed in the same iteration — so
  it measured neither. A two-arm study on the same data, the same seed and
  the same 1,200-episode / 45-epoch budget, with the stem as the only
  variable, put `patchify` ahead: 0.85 success against 0.45. The param text
  now states that result, records that only `conv` has been run at the full
  2,400-episode / 110-epoch budget (0.97), and says the knob exists to settle
  exactly this. What is not here: discretized action tokens (the OpenVLA
  family) would be a third `head_type` rather than a rewrite, and nobody has
  written it; and `VLA` is in neither the sidebar's curated category order
  nor the empty-canvas gallery's, so the nodes sort in after the taught
  categories and the example lands in the gallery's catch-all section.

- **Video on the canvas — a run can write a clip and the results panel plays
  it** ([#310], the first slice of epic [#309]). One `node_status` event is
  capped at `RUN_EVENT_PAYLOAD_CAP_BYTES` — 128 KB, two orders of magnitude
  under a clip — so video cannot ride the event stream the way
  `MEDIA_IMAGE`'s base64 PNG does. It travels by *reference* instead: nodes
  write files under a new `settings.MEDIA_DIR` (`<data>/media`,
  `assets/media` in project mode), the new `GET /api/media/{path}` serves
  them inline with a real `Content-Type` — the existing download routes force
  `application/octet-stream`, which a `<video>` element cannot play — and the
  new `MEDIA_VIDEO` port kind carries a small validated dict of `path` /
  `url` / `format` plus optional `fps`, `frames`, `width`, `height`, `bytes`.
  `FileResponse` answers Range requests, so seeking in the player works.

  Zero new Python dependencies, on the tensorboard precedent that turning a
  feature on should cost an install nothing — torchvision removed its video
  API in 0.26 and vendoring PyAV for one feature is not the trade.
  `VideoWrite` accepts `(T,C,H,W)` or `(T,H,W,C)`, float `[0,1]` or uint8,
  gray or RGB, and encodes gif through Pillow — always available — or mp4 by
  piping rawvideo to an `ffmpeg` binary when one is on `PATH`. `format: auto`
  picks mp4 exactly when ffmpeg is there, and the error when it is not names
  the gif fallback. It also emits a middle-frame PNG on a `MEDIA_IMAGE` port,
  capped at 256 px on its longest side, so a clip has a face in any client
  that has not learned the video kind. `VideoLoad` is the other direction —
  gif via Pillow, mp4/webm via `ffmpeg`/`ffprobe` — returning `(T, 3, H, W)`
  float `[0,1]`, with `max_frames` to stop the decode early and `stride` that
  scales the reported fps down so playback duration holds. Both are
  `cacheable = False` for `ImageWriter`'s reason: the file on disk *is* the
  output, so a cache hit would hand back a reference to a file that may no
  longer exist.

  The frontend `LogKind` union gains `'video'`, and the panel plays mp4 in
  `<video controls loop>` and gif in `<img>` — a gif is an animated image,
  not a valid `<video>` source. The wire validator forwards only a closed
  list of reference keys and refuses a path that is not relative, judged
  under `PurePosixPath` *and* `PureWindowsPath` because `Path.is_absolute()`
  is platform-shaped in both directions: POSIX waves `C:/leak/a.mp4` through
  as a filename and Windows waves `/leak/a.mp4` through as drive-relative.
  `..` is refused as any component, not only as a prefix. `/api/media` is
  read-only — files arrive only by a node writing one, there is no upload and
  no delete — so its GETs stay unauthenticated reads like every other
  download route, and the extension allowlist means a file written with any
  other suffix is unreachable through it.

- **`CausalLMModel` can now be ablated: grouped-query attention, qk-norm, and
  a bias switch** ([#299]). The node shipped able to train exactly one
  architecture. Studying architecture needs knobs that change it, and these
  three land as advanced params whose defaults leave today's model
  bit-for-bit unchanged.

  `n_kv_heads` (0 = `n_heads`) is grouped-query attention. At the default the
  fused `qkv` projection is kept exactly as it was, so every existing config
  keeps its parameter shapes and its initialization stream; below `n_heads`
  the module switches to split `q` / `kv` projections and SDPA's
  `enable_gqa`, and `n_kv_heads=1` is multi-query attention. It has to divide
  `n_heads` evenly, and the error names both parameters rather than only the
  one that was typed. On the default 203,668,480-parameter configuration the
  trade is readable straight off the node's `param_count` output: 184,775,680
  at `n_kv_heads=4`, 180,052,480 at 1.

  `qk_norm` RMS-normalizes each head's queries and keys before the attention
  dot product — the standard intervention for training at high learning rates
  — for 1,536 extra parameters on that same configuration, all of them 1-D
  gains the initialization pass deliberately leaves at one. `bias=false`
  gives Llama-style bias-free attention and MLP linears, 110,592 parameters
  lighter. All three join `structural_params`, so editing one honestly
  discards the weights persisted for that node rather than trying to load a
  checkpoint into a different shape. The scope is training-time architecture:
  GQA's other well-known payoff is a smaller KV cache at decode time, and
  `TextGenerate` deliberately keeps no KV cache at all, so what moves on the
  canvas is parameter count, memory and quality — not generation speed.

- **`DataMixDataset` — an eighth LLM node, for mixing corpora** ([#300]).
  What ratio of TinyStories to wikitext? Does easy-then-hard ordering help?
  Neither question could be asked on the canvas, because `LMTokenizedDataset`
  takes one corpus. `DataMixDataset` takes two to six — dynamic
  `corpus_1..corpus_N` ports driven by a `sources` param, the same
  `resolve_count_param` convention `ComposeTransform` uses — and emits one
  dataset of raw text rows for `LMTokenizedDataset` to tokenize, plus a
  `num_rows` scalar and a per-source row-count breakdown in the run log.

  `interleave` draws rows proportionally to `weights`, seeded and without
  replacement, so the same seed over the same inputs reproduces the same
  mixture exactly; picks are drawn in chunks of 8,192 so a million-row corpus
  does not put a Python loop around a kernel launch. Rows within one source
  keep their relative order — shuffling stays `DataLoader`'s decision,
  downstream. `concat` is the curriculum: `corpus_1` in full, then
  `corpus_2`, and so on. Two behaviours are documented on the params rather
  than left to be discovered: a source that empties stops being drawn and the
  remaining weights renormalize, so the tail of a mixture is whatever corpora
  still have rows; and a blank `weights` means equal weights, the only
  default that is valid at every source count. The mixture itself stores only
  `(source, row)` index pairs and reads through a new `MixedTextDataset`
  adapter, so mixing two Hugging Face corpora never materializes their text.
  The node is `cacheable = False`, since it consumes live dataset handles a
  fingerprint cannot describe.

- **The training loop can now run on the optimizer-step clock, and report on
  itself while it does** ([#297], [#298]). `TrainingLoop` stepped its LR
  scheduler once per epoch, full stop. A step-budgeted language-model run —
  `epochs=1` with `max_steps=1500` over a packed corpus — therefore took one
  scheduler step for the entire run: the acceptance run for epic [#292]
  declared `OneCycleLR(total_steps=1500)`, traversed about a tenth of a
  percent of it, and trained at an effectively constant learning rate. It
  still converged, to a validation perplexity of 19.17, which is exactly what
  makes it worth fixing — the schedule the graph declared and the schedule
  that ran were different objects, and nothing said so.

  `TrainingLoop.scheduler_step` picks the clock: `epoch` is the historical
  behaviour and stays the default, `optimizer_step` advances the scheduler
  exactly once per applied optimizer step. `ReduceLROnPlateau` is
  metric-driven and stays per-epoch in both modes, because there is no
  per-step metric for it to react to. `LRScheduler` gains the three shapes a
  pretraining run actually asks for — `warmup_cosine`, `warmup_linear` and
  `constant_with_warmup` — each a `SequentialLR` composing a linear ramp from
  ~0 over `warmup_steps` with, respectively, a cosine decay, a linear decay,
  or a hold, all denominated in scheduler steps over `total_steps`.

  Four telemetry switches ([#298]) make the run something you can study
  rather than only watch, all off by default and all thinned by
  `log_interval`. `log_grad_norm` records the pre-clip global gradient norm
  as a `grad_norm` series — free when clipping is on, because
  `clip_grad_norm_` returns that number anyway, and measured through an
  infinite-threshold clip call when it is not, so the fp16 unscaling is
  identical either way; with `grad_clip_norm` set, a `grad_norm_clipped`
  series makes the clipping pressure visible. `log_update_ratio` records
  `||lr * grad|| / ||weights||`, the classic learning-rate health signal,
  around 1e-3 on a healthy run. `val_every_steps` runs the wired
  `val_dataloader` mid-epoch and records its own `val_loss_step` series
  against optimizer steps — for an `epochs=1` run that is the only way to get
  a validation curve instead of one terminal point — and the pass consumes no
  RNG, so the training stream is undisturbed. `checkpoint_every_steps` writes
  step milestones through the existing periodic-checkpoint path, each stamped
  with its step count so the milestones are distinct files rather than a
  rolling latest. That stamp is the trade: the checkpoint's `epoch` field
  carries the step count, so resuming `start_epoch` from one of them is not
  meaningful, and the parameter says so. Every series goes to the run's
  metric store and to TensorBoard through the same call, so the two cannot
  disagree about what was recorded.

- **`TrainingLoop` now hands out the optimizer it actually trained with**
  ([#148]). `CheckpointSaver.optimizer` could only be fed from the
  `Optimizer` node, and the checkpoint it wrote was correct for two reasons,
  neither of them visible on the canvas: `_prepare_optimizer` usually mutates
  that same object in place, and the `train.model -> save.model` edge happens
  to force `TrainingLoop` to run first. The `rebuilt` branch breaks the first
  one outright — when the optimizer on the port does not line up with the
  model, the loop constructs a fresh one and the object the graph saved never
  trains at all, so the checkpoint stored optimizer state that had never seen
  this model. No error, and a file that looks entirely valid. The new
  `optimizer: OPTIMIZER` output carries whichever optimizer the run settled
  on, on every path including an interrupted one — which is precisely when
  the optimizer state matters — so the save path becomes an edge you can draw
  instead of an assumption you have to know about. Additive: existing graphs
  are unaffected, and no shipped example is rewired here.

- **The layers editor can now build a recurrent or attention model**
  ([#346]). The backend's `_build_layer` already knew how to construct
  `LSTM`, `GRU`, `MultiHeadAttention`, `TransformerEncoder`,
  `TransformerDecoder` and `SelectIndex`, but none of them were in the
  editor's palette — the only way to get one into a layer-editor model was to
  hand-edit the serialized spec. All six are now draggable, plus a brand-new
  `RNN`, and `graphSerialization` learns eight new type names (those seven
  and `Reshape`, which is recognised on load but is still not in the palette)
  so a file containing one stops round-tripping as `Unknown`.

  `RNNBlock` is new on the backend beside `LSTMBlock` and `GRUBlock`: the
  plain-tanh cell the gated ones exist to improve on, without which the
  controlled comparison that motivates gating at all — same graph, same data,
  same seed, swap the recurrent layer — could not be built here. All three
  recurrent wrappers now default to `batch_first=True`, because inside a
  layer-editor model the input always arrives from a DataLoader, which yields
  `(batch, seq, feature)`; torch's own default would read that as `(seq,
  batch, feature)` and silently transpose the two, training on nonsense with
  no error anywhere. The editor's param form is int/float only, so this could
  not be a checkbox — it is the default instead, and an explicit
  `batch_first` in the layer spec still wins. `RNNBlock` joins the curated
  `full_model` unpickling allowlist ([#288]) alongside its siblings, so a
  model containing one loads back. The two new palette groups reuse hues
  rather than adding them: Recurrent takes the blue the canvas already paints
  an RNN node and Attention the purple it paints a Transformer node, so a
  layer inside `SequentialModel` is the same colour as the node it
  corresponds to — the pairing table went from eleven roles to thirteen, not
  from seven hues to nine.

- **`SyntheticSequence` and `MaskedFill` — the two nodes a sequence lesson
  could not be built without** ([#346]). The Data category's three synthetic
  generators are all spatial or tabular — `SyntheticDataset` makes 2D points,
  `SyntheticSegmentation` an image plus a mask, `SyntheticShapes` an image —
  so the recurrent nodes had no zero-download dataset to train against at
  all: one forward pass on a hand-typed `TensorInput` was the whole story.
  `SyntheticSequence` emits the standard *memory* benchmark — a
  length-`seq_len` sequence of distractor tokens with the answer hidden at
  one end and a label obtainable only by carrying it across. The
  `recall_first` / `recall_last` pair is the point: identical generator,
  identical shapes, identical task difficulty, dependency length `T` versus
  1, so flipping one dropdown isolates *distance* as the variable and shows a
  plain RNN's gradient dying. Answers occupy tokens `0 .. n_classes-1` (they
  are also the labels) and distractors the range above, and a `vocab_size`
  output reports the `num_embeddings` a downstream `Embedding` needs. Each
  sample is `(sequence (T,) int64, label int)`, which drops straight into
  DataLoader then TrainingLoop with no adapter, and the whole tensor is
  materialised once under one seed so a shuffling DataLoader with any worker
  count stays deterministic.

  `MaskedFill` applies a boolean mask — `AttentionMask`'s `True = blocked`
  convention, broadcasting by torch's normal rules so a `[seq, seq]` mask
  covers `[batch, seq, seq]` or `[batch, heads, seq, seq]` scores unchanged,
  and a non-boolean mask is read as non-zero = blocked. Until now
  `scores.masked_fill(mask, -inf)` was reachable only from *inside* a
  packaged attention node, so a graph that spells attention out one node per
  step — `MatMul`, `ScalarMultiply`, `Softmax`, `MatMul` — could build a
  causal mask and had no way to apply it: the masking half of the mechanism
  was the one step that could not be shown on the canvas. The default fill is
  `-inf` and the node belongs *before* the softmax, which is what makes a
  blocked position get exactly zero probability while the survivors
  renormalise to sum to 1. `zero` and `custom` fills are offered and
  documented as not giving correct attention weights.

- **`batch_first` on `MultiHeadAttention` and `PositionalEncoding`**
  ([#346]). Both took torch's transformer layout, `(seq, batch, embed)`,
  while the recurrent nodes work in `(batch, seq, feature)` — so the two
  halves of a sequence model disagreed about which axis was which. Both nodes
  now carry a `batch_first` param that switches the accepted 3D layout to
  batch-first; 2D input is `[seq, D]` either way. It defaults to `False`
  because existing graphs were built against the old layout. On
  `MultiHeadAttention` it is listed in `structural_params`, so flipping it
  drops the persisted module and builds a fresh one rather than reusing a
  differently-shaped `nn.MultiheadAttention`, and the verbose step trace
  stops transposing for display when the input is already batch-first.

- **Eight RL nodes: the canvas can now run a policy in an environment, score
  it, and train a reward model on preferences** ([#347]). The RL category had
  `EnvWrapper` (gymnasium's CartPole), `DQN`, `PPO`, `RewardModel` and
  `KLDivergence` — and no way to execute the sentence every algorithm starts
  with, "use the current policy to collect a batch of trajectories". Rollout
  was faked with a `TensorInput`, which meant the one thing that makes
  reinforcement learning *reinforcement* learning was the one thing a student
  never saw run. The change is purely additive: eight new node classes, eight
  new test files, and zh-TW descriptions — no existing file was modified.

  `GridWorldEnv` is the textbook N-by-N grid with no gymnasium dependency:
  start top-left, goal bottom-right, traps where you put them, reward sparse
  and terminal by default (0 per step, +1 at the goal, -1 in a trap, 30-step
  cap). It is a plain object exposing only `reset()` and `step(action)` —
  anything more is surface a lesson has to explain away — and state is a
  one-hot over cells, so a single `Linear` is an exactly-expressive tabular
  policy. `PolicyRollout` runs a policy in it for `episodes` rollouts and
  returns the batch flattened: `states`, `actions`, `rewards`, `logits`,
  `log_probs`, plus per-episode `returns`, `episode_lengths`, `episode_ids`,
  a `success_rate` and two text tables. Actions are *sampled* from
  `softmax(logits / temperature)`, never argmaxed — that is both the
  exploration dial and the entire basis of the group baseline below — and
  `log_probs` is recorded at sampling time because that number is PPO's
  `log_probs_old` and is unrecoverable once the policy updates.

  `Discount` folds a reward sequence backwards into `G_t = r_t + gamma *
  G_{t+1}` — one right-to-left pass, linear time — and restarts the fold at
  each boundary named by `episode_ids`, so one episode's ending cannot leak
  into the previous one's returns. `PPOClipObjective` returns every part of
  `min(r*A, clip(r, 1-eps, 1+eps)*A)` rather than just the value: the
  unclipped term, the clipped term, the minimum, a mask of which samples the
  clipped branch actually decided, the ratio used, the scalar loss and a
  `clip_fraction`. *Which branch won* is the part a lesson is trying to show,
  and the mask is deliberately "the clipped branch decided this", not "the
  ratio left the interval" — at zero advantage the two branches agree and
  nothing was truncated. `GroupRelativeAdvantage` is GRPO's one change to PPO
  on its own: `A_i = r_i - mean(r)` within each group, with an optional
  `expand_index` input that broadcasts a per-episode advantage back over
  every step.

  `PreferenceDataset` and the two Bradley-Terry nodes make reward hacking
  reproducible rather than anecdotal. The dataset spreads true quality thinly
  across `signal_dims` coordinates and plants one loud *shortcut* coordinate
  that tracks quality in the training split and is pure noise in the holdout;
  nothing else about the two splits differs. `BradleyTerryLoss` is the
  arithmetic alone — `P(w beats l) = sigmoid(r_w - r_l)`, `loss = -log P`,
  computed through `softplus(-diff)` so a huge score gap does not overflow —
  which is what lets a lesson show that *only the difference matters*, and
  therefore why two reward models' scores are not comparable at all.
  `BradleyTerryTrain` fits the model and measures accuracy on *both* splits
  every epoch, because the gap is the only thing that can see the shortcut:
  at the defaults training accuracy reads 1.0000 either way, while holdout
  accuracy is 0.9609 with `shortcut_strength = 0` and 0.7773 with the
  shortcut planted, an ordering asserted across five seeds.

  Honest limits, taken from the nodes' own docstrings. The reward-hacking
  demonstration is a *gap*, not a divergence curve — at 512 synthetic pairs
  the fit is essentially immediate, so there is no "learns it right, then
  learns it wrong" phase to watch, and `shortcut_strength = 0` is the control
  that attributes the gap to the shortcut rather than to ordinary
  overfitting. A GRPO group where every sample scores the same yields
  all-zero advantages and teaches nothing, which is a constraint on the task
  rather than a bug. `GridWorldEnv`, `PolicyRollout` and `BradleyTerryTrain`
  are `cacheable = False`, each for a stated reason — an env carries position
  state, a rollout is stochastic experience, a trained model would come back
  already fitted. A device-safety test pins the rest: no RL node declares a
  device or reaches for a GPU, `PolicyRollout` forwards on the model's own
  device and records back on the CPU so no downstream node has to know where
  the policy sat, and the numbers do not move with the device. No example
  graph ships with them.

- **The settings popover shows what this server is running, and how much its
  caches are holding** ([#193] item 2). `/api/health` has reported the
  running version, the registry counts and a per-store cache byte breakdown
  since #135, and the frontend read exactly one field of it — `project`,
  once, at bootstrap — and dropped the rest. A user on a bounded memory
  budget had no way to see how close they were, and a bug reporter had no way
  to state their version from inside the editor. A "This Server" section at
  the bottom of the gear popover now shows the version, the node and preset
  counts, and each cache store's usage against its budget. The backend is
  untouched.

  It reads `/api/health` when the popover opens — `SettingsPopover` renders
  nothing while closed, so "fetch on open" needed no plumbing — with a
  Refresh button rather than a poll: the numbers do move during a run, but a
  timer costs a request per interval for figures nobody is necessarily
  reading. A read that fails leaves an inline line and *keeps* whatever
  numbers it already had, which says which half of the panel is
  untrustworthy; a toast would have outlived the popover it belongs to. The
  three stores do not share a shape, so `caches` is read as an open map of
  numbers rather than a named-field interface: the budget is `max_bytes` for
  the run-output and node-state stores but `max_bytes_each` for the execution
  cache (one instance per WebSocket, so the total has no single ceiling), and
  a store this build has never heard of is listed under its raw name rather
  than dropped. A configured budget of zero means *unbounded* to every store,
  so it renders as a bare size rather than as "1.5 GB of 0 B", which would
  say catastrophically over the limit when it means the exact opposite.
  `formatBytes` steps by 1024 and still says KB/MB/GB, because the budgets it
  prints are configured that way (`EXECUTION_CACHE_MAX_MB * 1024 * 1024`) —
  dividing by 1000 would render a configured 512 MB ceiling as "536.9 MB" and
  read as the app misreporting the setting — and it promotes on the *rounded*
  value, so 1048575 B prints "1.0 MB" and not "1024.0 KB". The caption says
  what a cache is and stops short of the tidy version of it: the weight store
  holds *trained* weights, so clearing that one costs training time rather
  than a recompute, unless a checkpoint was saved.

### Changed

- **A `full_model` file CodefyUI wrote now loads back into CodefyUI**
  ([#288]). [#222] had made the loader work by widening torch's restricted
  unpickler to `torch.nn`'s own classes; [#283] had made the saver work. The two
  never met: CodefyUI's own module classes are not in `torch.nn`, so the product
  wrote a valid file it then refused — including every layer-editor model, all
  of which are a `GraphModelModule`. That was a trust decision rather than a
  bug, and #288 took it: a CodefyUI instance is a localhost or intranet
  deployment, so the gate widens by one **curated list of exact classes**, never
  a wildcard and never a module prefix (`app.custom_nodes.*` is code the user
  uploaded; an `app.` prefix would have admitted it). `weights_only=True` stays
  on and #222's detonating-payload test still passes.

  The admission rule has two halves, because admitting a class by name lets a
  file both restore its attributes AND call its constructor: torch's restricted
  unpickler runs `func(*args)` for any allowed name, so `cls(...)` is reachable
  with file-chosen arguments — which was already true of `torch.nn`'s classes
  under [#222]. So an admissible class defines no `__reduce__` / `__setstate__` /
  `__getnewargs__`, *and* has a constructor that touches no files, no network
  and no global state (a local `torch.Generator` is fine; `torch.manual_seed` is
  not). All 24 of CodefyUI's `nn.Module` classes were audited against both
  halves, the result is recorded per class next to the list, and two tests keep
  it honest: one re-derives what is mechanically checkable in each half (no
  pickle hooks; no dangerous call in the constructor or the module-level helpers
  it reaches), the other fails when a new `nn.Module` is added to `app.nodes`
  and not audited, so the list cannot rot back into the trap.

  One edge remains, stated at save time and in the new
  [Saving and Loading Models](https://docs.codefyui.com/usage/model-files) page:
  a `full_model` file is no longer self-contained — an older CodefyUI refuses
  it, and plain torch needs `weights_only=False` plus the backend package
  importable. `ModelSaver`'s save-time note says which of the three cases a file
  is, derived from the same allowlist the loader reads, and now inspects
  function-valued attributes as well as module classes so it cannot promise a
  round trip the loader will refuse. `state_dict` mode is byte-for-byte
  unchanged. (A second edge — a `TransformerEncoder` / `TransformerDecoder`
  layer that still did not load — was closed by the entry below before either
  reached a release.)

- **The transformer demos' `full_model` checkpoints load back too** (follow-up
  to [#288]). #288's allowlist admitted CodefyUI's own module *classes* and no
  functions, which left the shape it was opened about still broken one level
  down: `nn.TransformerEncoderLayer` and `nn.TransformerDecoderLayer` store
  their activation as a plain callable attribute, so every transformer
  checkpoint — a `TransformerEncoder` or `TransformerDecoder` wrapper, and any
  layer-editor graph containing one — saved fine and was refused on the way back
  in. The gap was pinned by two *strict* xfails so it could not pass unnoticed.

  The maintainer's ruling, 2026-08-12: torch-owned activation functions are
  admitted **by exact identity**, because a pure tensor function invoked with
  arbitrary file-chosen arguments has strictly *less* surface than the
  already-admitted classes' constructors — which the same REDUCE path can also
  invoke. Admitting `nn.Linear` already admits `nn.Linear(*file_chosen_args)`;
  admitting `F.relu` admits a call that returns a tensor or raises. #288 had
  admitted the larger surface and refused the smaller one, which was
  inconsistent rather than cautious. A function is admissible when it is
  torch-owned, a pure tensor operation, free of filesystem / network / process
  side effects, and free of global-state mutation.

  Enumerated from the save side, like the class list: a sweep over every layer
  the layer editor builds, every admitted module family and the graph model
  finds exactly one stored callable — `F.relu`, torch's default activation, as
  no CodefyUI node exposes the choice. `torch._C._nn.gelu` is admitted beside it
  because for a layer built the documented way — `activation` as a *string* — it
  is the only other value that attribute can hold, so over string-constructed
  layers the enumeration is complete rather than merely current. Passing a
  callable straight in (`activation=torch.tanh`) bypasses that mapping and
  stores it verbatim; such a layer is *not* admitted, and gets the save-time
  warning naming what it stored and a refusal by name on load — the widening is
  two identities, not an activation slot that stopped being checked. Two names;
  never the `torch.nn.functional` namespace, which also holds
  `handle_torch_function` and would admit whatever torch adds there next. Three
  tests keep it honest: the
  criterion is re-derived per entry, the save-side sweep must agree with the list
  in *both* directions (a stored function that is not admitted, and an admitted
  name nothing stores), and a sibling function from the same module is still
  refused by name. The save-time note stops warning about a file that now loads,
  because it reads the same widened allowlist.

- `components/SubgraphEditor/` is now `components/LayersEditor/`. It never
  edited a nested graph — it edits one node's `layers` param — and since real
  graph nesting landed, two unrelated features had been reading as one. The
  store surface (`layersModalNodeId`, `openLayersModal`, `closeLayersModal`,
  `updateNodeLayers`) and the 34 layers-editor i18n keys (`layersEditor.*`,
  out of the `subgraph.*` namespace nesting also occupies) move with it. No
  behaviour change. (#199)

- **A `Map` body ran with no execution context, so augmentation inside one was
  silently unseeded** ([#196]). The loop called `instance.execute(inputs,
  params)` directly — the last node-execute call site in the repository that
  did not go through `invoke_node` — so every node in a Map sub-graph saw
  `context=None`. `seed_pipeline` returns the pipeline unchanged when there is
  no context, so a seeded run's augmentation inside a Map was neither
  reproducible nor isolated, with no error and no warning. The body also lost
  its cancellation flag, its metric/artifact sink and its device.

  The body now gets a per-node **copy** of the run's context (the rule the
  engine has followed since [#253]), with the inner node id qualified by the
  Map's own — `map1__node_0` — because preset internals are named `node_0`,
  `node_1`, … and three things key off that field: the transform seed label,
  `StatefulModuleMixin`'s weight key, and the node id on every signal. The
  body deliberately does *not* get the Map's progress callback, which the
  engine binds to the Map node's id.

- **A preset built from a node with param-driven ports lost the extra ports**
  ([#196]). Preset extraction and the preset registry both read the static
  `define_inputs()` / `define_outputs()`, which answer for the *default*
  params. A `ComposeTransform(steps=5)` therefore reported two ports however
  many it had, so `step_3`..`step_5` never reached `exposed_inputs` and edges
  into them had nowhere to reattach when the preset was dropped back onto a
  canvas. `PythonScript` was affected in both directions. Both sites now use
  the dynamic form, which the params were already in scope for.

- **The metrics CSV export was open to formula injection, and unreadable in
  Excel** ([#196]). `csv.writer` quotes commas, quotes and newlines correctly,
  but quoting is not what stops a formula: a spreadsheet evaluates a cell
  beginning `=`, `+`, `-`, `@`, tab or CR. Two columns are user-influenced —
  `name`, which any plugin or custom node picks when it calls
  `context.log_metric`, and `node_id`, straight off the graph JSON. Text cells
  are now prefixed with an apostrophe when they lead with one of those;
  numeric cells are untouched, so a negative value stays a number. The body
  also gains a UTF-8 BOM: `charset=utf-8` is not enough for Excel on Windows,
  which reads a BOM-less CSV in the ANSI codepage and mangles every non-ASCII
  name — in a product that ships a zh-TW locale.

- **`ImageFolderDataset` validated the directory tree and never a single
  file** ([#197]). `ImageFolder` accepts anything with an image extension, so
  a truncated, zero-byte or merely renamed `.png` built fine and then raised
  `PIL.UnidentifiedImageError` from inside a DataLoader worker, potentially
  minutes into training, naming nothing actionable. The node now opens an even
  spread of at most 32 files at build time — a fixed cost that does not grow
  with the dataset — and names the first unreadable one.

- **The three port-count params disagreed with the canvas about anything with
  a trailing character** ([#197]). `ComposeTransform`'s `steps`,
  `PythonScript`'s `input_ports`/`output_ports` and `Split`'s `chunks` each
  spelled their own `int(raw)`, while the canvas reads all three with
  `parseInt(String(raw), 10)`, which takes a numeric *prefix*. So
  `{"steps": "5.7"}` drew five handles and validated two, and an edge into
  `step_3` was refused as an invalid input port. All three now share one
  helper that mirrors `parseInt` — including on `"1e3"`, where the obvious
  `int(float(raw))` fix would have traded one divergence for another. Only
  reachable through hand-edited or externally-generated graph JSON.
- **A graph with a non-numeric value on a bounded parameter crashed the
  validator instead of being refused** ([#193]). `validate_graph` compared
  every value straight against its declared `min_value`/`max_value`, so
  `"abc" < 0.0` — or `null < 0.0` — raised a `TypeError` that escaped the
  function entirely. `POST /api/graph/run` turns that function's *return
  value* into its 409 `invalid_graph` response, so the client got a 500
  naming nothing at all. Every parameter with a declared bound was reachable
  this way, on every node, not just the training ones.

  `null` is the case the canvas can produce by itself: clearing a numeric
  input yields `NaN`, which `JSON.stringify` writes as `null` into the saved
  graph. A non-comparable value is now reported as an ordinary validation
  error naming the parameter.

- **The execution WebSocket read `"deterministic": "false"` as a request for
  deterministic kernels** ([#189]). The socket coerced the flag with
  `bool()` while passing its sibling `seed` through untouched, so a client
  bug became a silently different run rather than the error the canvas
  already knows how to display. Both halves of the reproducibility pair now
  follow the same rule, and a non-boolean is refused with a message saying
  so.

- **Determinism could stay applied after the run that asked for it had gone**
  ([#190]). `execute_graph` enters the refcounted determinism scope by hand
  and pairs it in a `finally`, and two statements sat outside that pairing:
  creating the outbox pump task, and awaiting it during teardown. Either one
  raising left the scope open, holding `torch.use_deterministic_algorithms`
  at the failed run's setting and suppressing every later run's baseline
  capture. Both are now inside the guard.

  Scope, measured rather than assumed: on CPython the depth does come back
  once the traceback is released, because finalising the suspended generator
  runs the `finally` that was skipped. So this is bounded by whatever holds
  the traceback — a stored exception, an unretrieved task — rather than
  permanent, which is less severe than [#190] states. It is still a
  correctness property resting on an interpreter detail nothing in the code
  states, on a setting that is process-global.

- **A failing wake-up on the run gate replaced the exception the run
  actually failed with** ([#190]). `_RunExclusion._wake` guarded the one line
  that cannot realistically fail and left the following `await` bare, and
  both callers release inside an `@asynccontextmanager`'s `finally` — where a
  raise substitutes itself for the body's exception. The hold was always
  given back correctly; only the reported error was lost.

- **`ModelLoader` with `load_mode="full_model"` could not load anything, by
  construction** ([#222]). The branch called `torch.load(...,
  weights_only=True)` on a file that is by definition a pickled `nn.Module`,
  and restricting the unpickler to tensors and a small allowlist is the
  entire point of that flag — so the mode failed for every input it was
  written to accept, and no test covered it, which is why the suite stayed
  green. It is a dropdown entry that has never worked, not a broken main
  path: `state_dict` is the default and no shipped example selects
  `full_model`.

  Fixed without weakening anything. `weights_only=True` stays on and is
  widened, for that one call, to the `nn.Module` subclasses `torch.nn`
  itself defines, via `torch.serialization.safe_globals`. A model made of
  stock torch layers now round-trips through `ModelSaver(save_mode=
  "full_model")` and back; a pickle naming `os.system` is still refused,
  because `os.system` is not a torch layer. The allowlist is *derived* — a
  walk over the loaded subclasses of `nn.Module`, filtered to the ones torch
  defines — so there is no list to maintain and it tracks the installed
  torch rather than the torch that was current when this was written.

  The other half of [#222] was that the failure was unreadable: a
  legitimate-looking option produced a raw unpickler traceback with no hint
  that a safe default was involved. A file the allowlist does not cover now
  names the class it stopped on, says that a full-model file is a pickle and
  loading one runs it, and gives the two ways out — re-save as a
  `state_dict`, or convert the file once outside CodefyUI. Anything built
  from a class that is not torch's (a custom node's, a plugin's, an
  attacker's) is refused rather than executed, which is the same line
  `plugin_validator` already draws for third-party code.

- **`value_bytes` now says when it stops measuring** ([#193]). The
  `MAX_WALK_ITEMS` cap already logged that its total was a lower bound;
  `MAX_WALK_DEPTH` returned a smaller number in silence, which makes an
  under-count indistinguishable from a genuinely small value. The module
  docstring also claimed over-counting as *the* safe direction — true of
  cross-measurement sharing, and not true of the three things that make the
  walk under-count, which is the direction that costs memory.

- **The canvas renders only the nodes the viewport can show** ([#162]). After
  #125 a 300-node drag still measured 49.3ms p95 against a 32ms budget, and
  the residue was React Flow re-rendering all 300 node components on every
  `pointermove`, including the ones nobody can see. React Flow's
  `onlyRenderVisibleElements` is now set on the main canvas.

  The three risks the issue named were checked against `@xyflow/react`
  12.10.1's own selectors rather than assumed: the MiniMap draws from
  `s.nodes` and not from the visible set, so it stays complete; an edge
  survives while the box spanning its two endpoints overlaps the viewport at
  all, so a wire with one endpoint off-screen still draws; box selection runs
  `getNodesInside` over the whole `nodeLookup`, and a node being dragged is
  force-rendered; and a node is force-rendered until it has been measured, so
  every node is laid out once and its size is known to layout and to the
  minimap even if it is never looked at.

  Two limits worth stating. The saving is proportional to how much of the
  graph is off-screen, so it is *zero* at the zoom `fitView` picks — a fitted
  graph is on-screen by construction — and pays at the zoom someone actually
  works at. Measured against the built app on a 320-node graph: 320 mounted
  at fit view (zoom 0.103), 21 at zoom 1.0, 11 at zoom 2.0, each equal to the
  geometrically on-screen set. And no unit test can watch culling work,
  because jsdom gives an unmeasured node zero area and zero area counts as
  visible — 300 of 300 still render there with the flag on — so the tests pin
  the wiring and a browser pass covers the behaviour. The store half is
  load-bearing and now pinned too: `onNodesChange` must keep applying
  `dimensions` changes, or `measured` never reaches our nodes, `@xyflow`
  drops `handleBounds` on the next commit, every node becomes force-rendered,
  and culling dies with the flag still set and every test green.

  One behaviour widens with it: a card that leaves the viewport unmounts, so
  React state local to it resets on the way back — the viz nodes' `expanded`
  toggle, and, until this change, a note's unsaved text. `NoteNode` kept
  typed text in the contentEditable DOM and wrote it to the store only on
  blur, which held while every way a mounted note could disappear began with
  a pointer press somewhere else, because a press blurs the note first.
  Culling adds the first press-free path — `zoomOnScroll` is on, so a wheel
  or pinch zoom can carry a focused note out of the viewport — and an unmount
  is not a blur, so the text was simply gone. The card now commits its draft
  on unmount while editing, and only text typed during that edit.

- **`TRANSFORM` wires are a lighter amber, so a dichromat can tell them from
  `DATASET`** ([#197] item 5). `#FFC107` and `DATASET`'s `#FF9800` meet at
  every `train_transform` / `eval_transform` port — they are always drawn
  touching — and sat 14.5 dE00 apart, nearly all of it on the red-green axis.
  Simulate deuteranopia and that collapses to 6.1 dE00 from `DATASET` and 2.5
  from `LIST`, which made `TRANSFORM` the closest pair in the entire type
  palette for a dichromat. `#FFE082` (Material Amber 200) keeps the hue — 91
  degrees in Lab, against the old 83 and `DATASET`'s 68 — and buys the
  distance in lightness instead, ~18 L* above `DATASET` rather than ~9.5:
  21.9 dE00 in normal vision, 12.6 simulated deuteran, 16.6 protan, and
  `TRANSFORM` is no longer any dichromat's closest pair. Lightness is the
  axis every viewer keeps, which is why the fix is a lighter amber and not a
  different hue. The light-export twin `--diagram-light-type-transform`
  deliberately keeps `#b78901`: that palette is drawn on white against a 3:1
  floor no lighter amber clears, and it is the same hue darkened, which is
  what a light-export colour is.
- `DATA_TYPE_COLORS` now lists its keys in the backend `DataType` declaration
  order, so the `PythonScript` per-port type dropdown — which is
  `Object.keys` of that map — reads in the same sequence as the enum, with a
  test pinning the order against a hand transcription of it. Membership is
  untouched; `TRIGGER` still has no entry, because it is control flow rather
  than a data port. (#197)

### Fixed

- **Clicking a sidebar example destroyed the graph you were working on, with
  nothing to undo** ([#348]). The Templates tab sent every click through
  `openExample`, which replaces the active tab's nodes, edges, subgraphs,
  description, save binding and tab name in one commit and — by design —
  pushes no undo frame. So a stray click on a list of ~30 examples took
  however long you had spent on the canvas with it, and Ctrl+Z did nothing,
  because from the undo stack's point of view nothing had happened. The hint
  under the list advertised exactly that behaviour: "Click an example to open
  it". Examples now **join** the canvas the way every other palette item
  does. Drag one out of the sidebar and it lands where you release the
  pointer, without the camera moving off the gesture that just finished;
  click one and it lands clear of the graph already there, with the viewport
  brought onto it. Either way the ids are remapped so nothing on the canvas
  can be overwritten, the tab keeps its own name, description and save
  target, and one Ctrl+Z takes the whole block back off. A template written
  by a newer CodefyUI is still refused, on the drag path as well as the
  click.

- **An unhandled `/api` path answered `405 Method Not Allowed` on every real
  installation, and `404` in CI** ([#285]). The catch-all that serves the built
  frontend is registered only when `frontend/dist/index.html` exists, and it
  accepts `GET` on any path. Starlette does not stop at the first route whose
  *path* matches: a route matched by path but missed by method is recorded as a
  partial match, and a partial match with no full match anywhere is answered
  405. So `DELETE /api/files/../../etc/passwd` — which no API route can match,
  because `{filename}` does not span `/` — reached the SPA handler, matched it
  by path, missed it by method, and came back "the resource exists, your verb
  is wrong". Both halves of that were false. The exclusion now lives in the
  route's *pattern* rather than in the handler body, where it could never have
  helped: the 405 is produced by the router, before any handler runs.
  Wrong-method requests to real endpoints still answer 405, which is why this
  is a lookahead on the catch-all and not an all-methods `/api` 404 route in
  front of it.

  The reason nobody saw it is the more interesting half. Four traversal
  assertions in `test_api_data_files.py` had been deterministically red for
  anyone who had run `pnpm build` and green in CI for as long as the catch-all
  has existed, because CI's checkout has no `frontend/dist` — so CI was testing
  the *less* representative environment, the no-Node release path having made a
  built `dist` universal for real users. A new `pytest (built frontend)` job
  runs the whole backend suite against a real `pnpm build`, with a step that
  fails if the SPA routes are not registered so the job cannot quietly decay
  into a fifth copy of the matrix; the existing matrix keeps covering the
  dist-absent state, which is what `cdui dev` runs. A sweep of the full suite
  in both states found those four and nothing else. Three SPA cache-header
  tests that had been skipped in CI since they were written now run there too.

- **`ModelSaver(save_mode="full_model")` died with a raw pickle error on any
  graph using Reshape, SelectIndex or a transformer block** ([#283]). Those
  layers — and four more with the same defect: TransformerDecoder, LSTM, GRU,
  MultiHeadAttention — were built from classes defined *inside a function*, and
  pickle stores a class by name, so there was nothing to write. The mode failed
  by construction on exactly these layers with `AttributeError: Can't pickle
  local object 'Reshape.__new__.<locals>.Mod'`, which names an internal and
  offers no way out — the same complaint [#222] made about the loader. The
  closure turned out to be incidental: each already took its configuration
  through `__init__` arguments, and the nesting only kept `import torch` off
  the node module's import path. They are now ordinary module-scope classes in
  `app.nodes.utility.sequential_modules`, imported inside the builder so the
  lazy-torch property is unchanged, and their attribute names are unchanged so
  existing `state_dict` checkpoints still load. What is still unpicklable — a
  custom node or plugin that builds its module in a function — is refused
  *before* the write, naming the class and pointing at `state_dict`, instead of
  leaving a half-written file.

  Saving is only half a round trip, and [#222]'s loader accepts `torch.nn`'s own
  classes only, so a full-model file containing CodefyUI's classes still will
  not come back through `ModelLoader` — including `GraphModelModule`, which
  every layer-editor model is. That was previously unreachable (nothing got as
  far as saving one); it is now reachable, so the saver says so at save time
  rather than letting the user discover it one node later. The file is valid
  and `torch.load(..., weights_only=False)` reads it outside CodefyUI;
  `state_dict` remains the round trip that works.

- **A published app's OpenAPI document advertised `http://` even when it was
  fetched over HTTPS** ([#275]). `servers[].url` was built with a literal
  scheme, which was true of the deployment CodefyUI was written for — one
  machine, loopback, no TLS — and stopped being true the moment the documented
  way to deploy it became a reverse proxy terminating HTTPS. A browser blocks
  the resulting call as mixed content, so Swagger UI's "Try it out" failed, and
  a generated client got the wrong base URL. The scheme now comes from the
  request, which uvicorn rewrites from `X-Forwarded-Proto` when it is run with
  `--proxy-headers` (reachable since [#272]). The header is deliberately *not*
  read by the application: doing so would let any client forge the URL a
  published app advertises to every integrator who fetches the document.

- **The canvas WebSocket refused graphs the HTTP routes accept, and said so
  only by hanging up** ([#274]). `WS /ws/execution` was never uncapped —
  uvicorn's `ws_max_size` bounded it, enforced while fragments are assembled —
  but that 16 MB was an inherited library default: nothing in this repository
  chose it, no launch path passed it, no document mentioned it, and it was four
  times *stricter* than the 64 MB `MAX_RUN_BODY_BYTES` the HTTP paths use, so a
  graph between the two was accepted by `POST /api/graph/run/{name}` and
  refused by the socket the editor actually uses. There is now a
  `WS_MAX_MESSAGE_BYTES` setting that defaults to `MAX_RUN_BODY_BYTES` — one
  graph ceiling, both transports — which `cdui start` and `cdui dev` hand to
  uvicorn as `--ws-max-size`. The refusal is also legible now: the close frame
  always carried code 1009 and a reason, and the editor threw both away and ran
  its generic reconnect, so "your graph is too large" reached the user as
  "Connection lost" followed by "Connection restored" and an unexplained
  failure on the next Run click. It now says the graph was too large.

- **The layers editor had its own colour scheme, and it was the old one.** The
  modal that edits a `SequentialModel`'s layers carried a layer-type palette in
  two hand-synced copies, on the pre-lift Material tones the rest of the app
  moved off when they were measured too dark to read on a dark surface. The app
  therefore had two purples, two blues, two reds and two blue-greys, and which
  one you saw depended on whether a modal was open. There is now one table, in
  `tokens.css` as its own `--layer-*` group, and the contrast gate checks it —
  393 colour relationships across 186 tokens, up from 337 across 175. Adding
  the gate found a real failure it then fixed: a layer node's header was the
  raw hue with a white title on it, 2.16:1 to 3.09:1 on all seven hues, and is
  now built the way a canvas node's header is. (#228)
- The non-convex collapse refusal now tells two same-named blockers apart by
  their canvas position — a message reading `Conv, Conv` named neither of them.
  (#200)
- A plugin's `onGraphChanged` now fires when only the subgraph definitions
  change. Renaming a block, or editing its insides and stepping back out, moved
  bytes that `graph.getGraph()` reports while telling a watching plugin
  nothing. (#200)
- The publish pre-flight now scans portable preset definitions. A SECRET-typed
  value baked into `presets[].nodes[].params` — the third and last place a
  graph file can carry a node — published cleanly, while the identical value
  one level up was refused. (#200)
- A node whose `"type"` is explicitly `null` no longer crashes the secret
  walkers with an `AttributeError`. Reachable only through the publish gate,
  which reads a file straight off disk with no validation; it failed closed
  (a 500, nothing written or leaked). (#200)

- **A stale `addToolbarButton` disposer removed the button that had replaced
  it** ([#186]). Re-adding a toolbar button id replaces the button, but the
  remove function returned by the *superseded* registration was keyed by id,
  so calling it took the live replacement down instead of doing nothing. A
  plugin that re-registers a button when its own state changes accumulates
  exactly those disposers, and the host tracks every one of them for teardown.
  The disposer is now scoped to the registration that produced it — the same
  discipline `nodes.registerRenderer` already used. `removeToolbarButton(id)`
  is unchanged and still removes whatever currently holds the id; both
  behaviours are now in the published contract and the plugin docs.

- **Opening an example carried the previous graph's description onto the tab,
  and could save the example over the file that was already open** ([#200]
  items 4 and 8). Three separate readers open a graph document — the
  Toolbar's Load, the Toolbar's Import, and the examples path in
  `openExample` — and each hand-sequenced five or six `tabStore` setters. A
  sequence written out three times is only ever as right as its worst copy,
  and the third copy was missing three things. It never wrote `description`,
  so the description of the graph that had been there stayed on the tab — and
  `description` is persisted through save, so the leftover was written to
  disk as the new graph's own. It skipped the `format_version` gate entirely,
  so an example or a plugin-shipped template written by a newer CodefyUI
  opened fully *editable* — the one direction that gate must never fail — and
  the next save silently down-converted it; the two Toolbar readers had the
  gate, the third did not. And it never touched the save binding, so an
  example opened into a tab bound to `foo.json` inherited `foo.json` as its
  save target and the next Save overwrote that file with no overwrite prompt,
  the prompt being skipped precisely because a bound tab is the one case Save
  is allowed to overwrite in place.

  There is one door now. `tabStore.loadGraphDocument(doc)` installs a whole
  document — nodes, edges, subgraph definitions, Teaching Inspector overlays,
  tab name, description, save binding and the read-only verdict — in a single
  state update, and all three readers call it. The version verdict is
  computed inside the action from the raw, untrusted `format_version` and
  returned to the caller, which owns only the notice it shows: a reader can
  no longer open a newer-format document editable by forgetting a line, and
  the gate fails closed, with a missing or non-numeric field reading as
  current-format. `description` and the overlays are written whether or not
  the file carries them, so nothing from the previous graph survives an open,
  and `activeSegment` is nulled with its list because an overlay naming
  head/tail ids the new graph does not have is a dangling reference.
  `boundFile` is a *required* field rather than an optional one, so the
  compiler asks every reader the question the third one never knew existed —
  Load binds to the sanitized file stem, Import and an example both unbind.
  And the ordering that used to be load-bearing — nodes before definitions,
  because `setSubgraphs` drops the sub-canvas stack without putting a canvas
  back — is gone along with the sequence: one `set`, so no subscriber can
  observe a half-installed graph.

  Opening a document still deliberately pushes no undo frame. A frame carries
  no description, no read-only flag and no tab name, so an undo that restored
  the previous graph's nodes under the new graph's description would be a
  worse lie than not offering the step at all. ([#348] has since taken the
  sidebar's click off the replacing path entirely; the Toolbar's Load and
  Import, the empty-canvas example list and Open in new tab still go through
  it.)

- **A template written by a newer CodefyUI merged straight into an editable
  graph** ([#200]). The two paths that *open* a document answer a too-new
  `format_version` by opening it read-only; `insertExample` — the
  merge-into-the-canvas path — never looked at the field at all. Read-only
  exists so an older build can never write back fields it does not
  understand, and merging those fields into an editable graph reaches the
  same place by a shorter road, because the next save writes the result.

  Read-only is not an available answer for a merge: there is no separate
  document to mark, and marking the tab would punish the user's own graph for
  what the template is. So the merge is refused outright, with a toast (en
  and zh-TW) naming the version and both ways forward — open it to view it
  read-only, or update CodefyUI. The gate reads the raw payload *before*
  resolution, because resolution is not pure: it merges the template's
  unknown presets into the palette, which a refusal decided any later would
  already have done. A refused template leaves the canvas, the tab's
  read-only flag and the preset list exactly as they were. This is the
  refusal [#348] later carried onto the drag path as well.

- **Undo put a deleted node back and left the Teaching Inspector overlay it
  had swallowed deleted** ([#200] item 2). An undo frame carried nodes, edges
  and subgraph definitions, and nothing about the segment groups. Every
  action that takes a node off the canvas also prunes the segments naming it
  — `deleteNode`, `collapseSelectionToSubgraph`, `expandSubgraphInstance` —
  because a segment whose head or tail is gone can never resolve a path, and
  that pruning was one-way: Ctrl+Z restored the node and left the overlay
  gone, with nothing on screen to say the step had only half happened. Since
  `segmentGroups` is persisted through save, the loss then reached the file.
  The bubble's own close button was worse — it had no undo entry at all, so a
  single misclick was an unrecoverable edit to the graph document.

  A frame now carries `segmentGroups` and `activeSegment`. The highlight
  travels with the list because it points *into* it: restoring the groups
  alone brings the bubble back unfocused, restoring the highlight alone
  leaves it naming a group that is not there. Creating an overlay and
  clearing one are undo steps of their own, both being single deliberate
  clicks; merely focusing one still is not, because that is a change of view,
  like selecting a node, and neither is the bulk `setSegmentGroups`, because
  opening a document is deliberately not undoable. Leaving a sub-canvas also
  pushes its exit frame when only the overlays changed in there, not just
  when a definition did: an overlay-only visit leaves every definition
  byte-identical, so the exit used to push nothing, throw away the inner
  stack holding that overlay's own undo entry, and hand back an outer stack
  whose top frame still carried the *pre-entry* overlays — at which point the
  next unrelated Ctrl+Z wiped the overlay as a side effect of undoing
  something else. Both compares are structural rather than by identity, so
  merely looking inside a block still costs no undo step.

  Underneath, the four near-copies of the frame builder that
  `pushUndoSnapshot`, `undo`, `redo` and `closeFrameHistory` each kept are
  now one `undoFrameOf`, and both consumers spread the frame instead of
  listing its fields — so a future field cannot be captured by one producer
  and quietly ignored by the other, which is the exact shape of this bug. Two
  tests assert that `undo` and `redo` apply *every* field a frame carries.
  Undo stacks are never persisted (`PersistedTab` has no `undoStack`), so no
  in-flight session holds a frame of the old shape and there is nothing to
  migrate.

- **Closing a canvas tab discarded the graph in it, permanently, with no
  confirmation** ([#331]). `removeTab` takes the tab's undo and redo stacks
  with it, so there was nothing left to undo from either — one misclick on
  the wrong tab and a whole graph was gone. The tab bar now asks first when
  the tab has anything in it, using the house confirm (`dialogStore` /
  `DialogContainer`, `variant: 'danger'` — the same family as the save-name
  prompt and the overwrite confirm), naming the tab and its node count so the
  user can see they clicked the wrong one. An *empty* tab still closes
  silently: asking about nothing is the noise that trains people to click
  through the dialog that matters.

  It asks for every non-empty tab rather than only the unsaved ones, and that
  is deliberate. `dirtyNodeIds` looks like a dirty flag but answers a
  different question — it is the partial-re-execution hint, `clearDirty`
  empties it at the start of every run, and `addNode` never adds to it at all
  — so a graph that was dragged together and run but never saved reads as
  perfectly clean, which is exactly the tab whose loss hurts most. Nothing in
  the store records "matches what is on disk": `currentGraphFile` says which
  file a tab is *bound* to, not that the two are identical, and there is no
  snapshot of the last save to diff against. "Saved and unchanged" is not a
  state this codebase can currently prove, and guessing it wrong is
  unrecoverable, so the extra dialog on a genuinely-saved tab is the cheap
  side of the trade until a saved-state signature exists.

  The node count sums the open `subgraphStack` frames as well as the visible
  canvas, for the same reason `buildPersistedTab` flushes the stack before
  persisting: `enterSubgraph` swaps the graph's nodes out into a frame, so
  standing inside a freshly created block leaves `tab.nodes` empty with the
  whole graph stashed one level up, and a naive `nodes.length` check would
  wave that tab through as empty. A *running* tab keeps its existing single
  question — the stronger one, since closing kills the run too — and now
  carries the graph warning as that dialog's body, so one click never
  produces two dialogs. Only the explicit per-tab close is intercepted;
  window unload and the last-remaining-tab path are untouched.

- **The schedule-length advisory told correctly configured per-step runs to
  break themselves** ([#308]). The check that compares an `LRScheduler`'s
  length against the run's was written when there was only one possible
  answer to "how long is this run" — `TrainingLoop.epochs` — and [#297]'s
  `scheduler_step=optimizer_step` never reached it. So the exact
  configuration that mode's own description recommends, `OneCycleLR` with
  `total_steps = max_steps`, emitted a `run_warning` on every single run
  telling the user to set `total_steps` to the epoch count instead. Wrong
  advice is worse than none: it is indistinguishable from right advice, and
  following it breaks a schedule that was already correct.

  The check now carries a clock through every branch. Per-epoch stepping
  still measures against `epochs` — the epoch-mode assertions are untouched,
  so nothing that read correctly before reads differently now — while
  per-step stepping measures against the run's optimizer-step budget, which
  has to be derived because no single parameter holds it: `max_steps` when it
  actually binds, otherwise `epochs * ceil(batches / accumulate_steps)`,
  rounding up because the loop applies an epoch's short accumulation tail as
  a step of its own. A budget that cannot be known before the run starts — an
  `IterableDataset` with no `max_steps` — produces no advisory at all rather
  than a guess, which would be the same failure in a new costume.

  The warmup families also got their first length check of any kind. They
  compose a `SequentialLR`, which matched none of the check's `isinstance`
  branches — so the one family whose entire point is a step-denominated total
  was the only one never checked, in either mode. The composed total is now
  recovered from the object itself, the last milestone plus the tail's own
  `T_max` or `total_iters`, and a tail that declares no length declines
  rather than inventing one. Three real traps come out of it: a ramp that
  never finishes, which the node's own default `warmup_steps=100` produces
  against a five-epoch run and which means the run never trains at the
  learning rate that was set; a total longer than the run, so the decay never
  finishes; and a total shorter than it, where `warmup_cosine` turns back
  *up* and the tail of the run trains at a rising learning rate while
  `warmup_linear` sits at ~0, spending compute without learning.
  `constant_with_warmup` has no cycle length to disagree about, so only its
  ramp is checked and the correct configuration stays silent. `T_max`,
  `total_steps`, `step_size` and `warmup_steps` on `LRScheduler` and
  `scheduler_step` on `TrainingLoop` now describe both modes instead of
  flatly contradicting each other one node over, with zh-TW twins and mode
  guards in the unit tests so the one-unit claim cannot quietly come back.

- **A resumed run put its per-step schedule back on the wrong clock**
  ([#316]). Where [#308] was wrong advice, this one was a wrong learning
  rate. `_fast_forward_scheduler` repositions a resumed scheduler by
  replaying one `scheduler.step()` per completed epoch — exactly right while
  the loop also steps once per epoch, and exactly wrong under
  `scheduler_step=optimizer_step`. A `warmup_cosine(total_steps=1500)`
  resumed after 1000 optimizer steps was replayed by a handful of
  epoch-steps and went back to training on a learning rate from the warmup
  ramp — still rising — for a run two thirds finished. Nothing warned,
  because from the scheduler's side a replay is a replay. Checkpoints
  carrying `scheduler_state_dict` take the state-restore path and were never
  affected; the fast-forward is the legacy fallback.

  Nothing stores the completed step count. A checkpoint carries `epoch` and
  no step field of any kind — `build_checkpoint` is the single writer both
  engine paths go through — and the run's own `metrics["total_steps"]` is an
  output with no port back into a resumed loop. So the replay count is
  derived instead, as `start_epoch * steps per epoch`, which is by
  construction where the loop leaves a per-step schedule at the start of
  epoch `start_epoch`. When there is nothing to derive it from — an
  `IterableDataset` or a hand-rolled generator, where the loader has no
  length — the replay is refused outright rather than falling back to the
  epoch count, with an advisory naming `CheckpointSaver.lr_scheduler` and
  `CheckpointLoader.lr_scheduler` as the route that needs no batch count and
  is exact in either mode. Guessing there would have reproduced this bug in a
  new shape.

  The restored-state branch reads the same clock, because it had the same bug
  pointed the other way: a per-step schedule comes back at `last_epoch=1000`
  for a run resuming at epoch 10, and comparing that against an epoch index
  accused the one always-exact resume route of holding an inconsistent
  checkpoint, on every per-step run. The derivation's limits are written down
  where the derivation lives rather than left to be found — an earlier leg
  over a different dataset size or `accumulate_steps`, an fp16 step skipped
  on an overflowing gradient, and a leg that `max_steps` cut off mid-epoch,
  which over-counts by up to one epoch's worth of steps (recorded at 24
  samples, `batch_size=6`, `epochs=5`, `max_steps=6`: a real 6 steps against
  a derived 8). Epoch mode is unchanged — same replay count, same log lines,
  same advisory text.

- **Retention finally sweeps the TensorBoard directories it has been
  logging** ([#196]). `RunStore.prune` collected `checkpoint`-kind artifact
  rows only, so every `tensorboard`-kind row's *directory* outlived the run
  it belonged to. Nothing else scans the runs tree, so those directories
  became unreachable litter the moment their row was pruned — one per
  training node per run, for the life of the install, and invisible because a
  default install gitignores the data root. The sweep now collects them too,
  by the same keep-last window, in the same transaction, with the delete
  dispatched off the event loop exactly as the checkpoint unlink already was.
  No new knob: retention is still only `RUN_RETENTION_KEEP_LAST`.

  The delete guard is [#224]'s `owned_checkpoint_path` reasoning applied to a
  tree. A row is a *claim*, not evidence — `kind` is free text and
  `ExecutionContext.log_artifact`, which the plugin API reaches, writes both
  the kind and the path — so a row labelled `tensorboard` must not be able to
  hand an unattended `rmtree` an arbitrary directory. The path is re-derived
  from `run_logdir(run_id)` for that row's *own* run, and anything resolving
  outside it, any symlink (checked before `resolve()`, so the delete can
  never resolve *through* a link), any `..` escape and any other run's log
  directory is skipped and logged, never raised: one odd row must not fail a
  whole prune. A review catch tightened it further — the expected root now
  resolves only the shared `runs/` ancestor and keeps the run id and `tb`
  literal, because resolving the whole prefix let a symlink planted at
  `runs/<id>` or `runs/<id>/tb` move both sides of the containment check to
  the same foreign place and pass. That is the same split [#224] already used
  for checkpoints. The parents the delete just emptied are then rmdir'd,
  stopping at the shared `runs/` root and at the first directory still
  holding anything, so the sweep does not trade a growing tree for a growing
  skeleton of empty directories.

  Two deliberate differences from the checkpoint sweep, both recorded in the
  docstrings where the code makes them: the delete is `shutil.rmtree`, so the
  guard is correspondingly stricter (per-run, not merely per-shape); and the
  `interrupted` exemption does *not* apply. That exemption exists to protect
  a resume point — event files resume nothing, and exempting them would leave
  unreferenced directories for precisely the runs a crashed server produces,
  which is the leak this closes. The augmentation docs and their zh-TW twin
  now also say how long the logs last, since a curve worth keeping past the
  window has to be copied out. The issue as filed named `Database.prune_runs`;
  that is the *publish* `runs` table, which cannot produce a TensorBoard
  directory at all — `open_run_writer` returns `None` unless the run can
  record artifacts, which the REST contract runner cannot — so the fix
  follows the correction comment on the issue rather than its body. Items 1-3
  of [#196] shipped in #280 and are listed above; this was item 4.

- **`Print` could kill a whole run over one character the console could not
  spell** ([#346]). `print` encodes with `sys.stdout.encoding`, which on
  Windows is the machine's ANSI codepage — cp950 on a Traditional Chinese
  install, cp932 on Japanese. Those cover Han characters fine; what they do
  not cover is the long tail of Unicode a graph legitimately carries. A
  superscript `T` (U+1D40) in a label is enough, and so is one stray
  character in text a language model generated. The resulting
  `UnicodeEncodeError` came straight out of `execute`, so the node failed and
  took the run with it — losing a five-minute training run at the final
  `Print` because the console could not render one glyph. The console now
  gets a lossy rendering (`errors="replace"`), and any other stdout failure —
  a closed or redirected stream included — is swallowed rather than raised,
  because echoing to a console is not worth failing a run for. The `__log__`
  string the UI displays never passes through that path and keeps the exact
  text, since the browser has no such limitation, and the value on the output
  port was always passed through untouched.

- **A plugin whose manifest `id` contains a hyphen registered its nodes under
  a different id than the rest of the product used** ([#350]).
  `official-template` is the id in the manifest, in the install directory, in
  `cdui plugin list`, in the examples route's `plugin:<id>` prefix, and in
  the `"type"` string that `qualify()`'s own docstring documents as the
  saved-graph form. The registry said `official_template:HelloPlugin`,
  because the id never reached discovery — it was re-derived from the Python
  package the pack is imported under, and that step is not reversible. A
  hyphen cannot appear in a module path, so `cdui_plugins.official_template`
  is the only importable spelling and nothing in it records that the
  underscore used to be a hyphen.

  Why it shipped green is the more useful half. `registry.get()` falls back
  to a suffix scan, so such a graph still resolved, validated and executed —
  every server-side check passes. The canvas has no such fallback:
  `resolveSerializedNodes` does an exact lookup and substitutes an empty
  definition on a miss, so the node renders as a blank box with no ports, and
  because those handles do not exist every edge attached to it is silently
  dropped on load. An example that is visibly broken while nothing anywhere
  reports a problem — which is exactly how the official plugin template's two
  `Demo` examples shipped.

  The manifest id is now threaded through: `install_plugin_finder` returns a
  named `PluginNamespace(nodes_dir, package_name, plugin_id)` rather than a
  pair that threw the id away, and `NodeRegistry.discover` takes an explicit
  `plugin_id`, with the lossy derivation kept as a documented fallback so the
  built-in discoveries are untouched. The three plugin call sites — the
  server lifespan, `rediscover_all` behind `POST /api/plugins/reload`, and
  `scripts/project.py` — each kept their own copy of the discovery loop,
  which is the mechanism that let one subsystem's spelling drift from the
  others; they now share one `discover_plugin_nodes()`. `/api/nodes`'s
  `provider` field reads the id off the registry key instead of the module
  path, so a single node entry no longer contradicts itself. The regression
  guard is in `test_chapter_examples.py`: every in-repo pack example's node
  types are checked against *exact* registry keys — deliberately not
  `registry.get()`, whose suffix scan would mask the mistake being guarded.
  There is no compatibility alias, because a second entry would duplicate
  every kebab-named node in the palette and no graph in the repository uses
  the underscored spelling. The companion fix is in the plugin template
  repository; both are needed for those two `Demo` examples to open.

### Internal

- **A codegen test asserted randomness by sampling for it** ([#277]).
  `test_no_seed_leaves_an_exported_run_on_torchs_own_entropy` ran the same
  exported graph twice with `--no-seed` and required the two stdouts to
  differ. That is probabilistic by construction, and on that graph the draw
  was eight independent coin flips — `RandomHorizontalFlip(p=0.5)` over a
  batch of eight — so a collision had probability 1/256 per run. It duly
  collided on the 2.2.0 release PR, whose entire diff was three version
  strings, and cost real time to establish that a version bump had not broken
  the code generator. `--no-seed` itself was never broken.

  The test now asserts the contract instead of sampling for it, against a
  purpose-built two-node probe graph: the first node installs a sentinel
  seed, the second reports `torch.initial_seed()`. Because the export
  re-seeds before *every* node, the sentinel is overwritten exactly when
  seeding is active and survives untouched exactly when it is not — so
  `--no-seed` must report the sentinel and the baked seed must report
  `derive_seed(4321, "probe")`. Both are equalities against values known
  before either run, so the test passes on every run or fails on every run.
  The seeded sibling above it is untouched: it compares two fixed outputs
  from two different explicit seeds, which is the shape that was already
  safe.

- **The plugin host's teardown belt could not survive being needed** ([#186]).
  Three latent gaps, none reachable from the shipped UI, all in the paths that
  run when a plugin is unloaded or hot-reloaded:

  A panel is deleted from the registry *before* its element is detached and
  the change is published *after*, so a throw in between left the published
  snapshot holding a panel the registry no longer had — a dock tab whose
  lookup returns `undefined`. The detach is now contained, so every caller
  publishes. The sweep that drops whatever a plugin left registered is
  likewise no longer able to abort: it used to propagate out of the teardown
  loop, skipping every later plugin's sweep and the widget-stack clear. It had
  never been observed to fail only because the tracked cleanups had already
  emptied the registries by the time it ran — the second line of defence was
  correct by accident, and would have failed in precisely the case it exists
  for. Both are now driven by tests that make them fail.

  The plugin event stream's tab tap also keyed on tab id alone, so a tab whose
  socket was replaced would have kept a handler on the discarded one and seen
  nothing from the live one — silently, with every count still looking right.
  It compares the socket now.

- **Two claims in the plugin execution-event docs were not true** ([#186]).
  The module presented its `rejected: true` and `reason: "not_running"` drops
  as load-bearing, and told plugin authors those frames "still consume a
  cursor" in the durable log. They do neither: the WebSocket handler answers
  both itself and sends no `cursor`, so the no-cursor rule already drops them
  and they occupy nothing in the log — which matters, because `cursor` is what
  the contract sells for detecting gaps. The guards stay (a plugin host runs
  against whatever server version is installed, and the day a refusal carries
  a cursor, forwarding it reports a still-running run as failed), but the docs
  now say which rule actually fires, and a test pins the real wire shapes.

- **`TrainingLoop`'s nested-batch device path finally has a caller, and a
  test** ([#312]). `to_device` has always mapped lists, tuples and dicts
  element-wise, so a batch whose `data` is itself a tuple was supposed to
  reach the GPU intact — but every dataset in `app/nodes` emitted a flat
  `(tensor, tensor)` sample, so the recursion had never carried a real
  training run and nothing would have failed if it stopped working.
  `PushWorldDemos` is the first shipped dataset whose sample is `((image,
  tokens, chunk), chunk)`, and an integration test now trains a `VLAModel`
  through the stock loop on that shape — both heads, a training loader and a
  validation loader — so the contract fails loudly if it regresses.
  `training_loop_node.py` itself is untouched.

- **Backend and frontend checks now run on every PR, not just path-matched
  ones** ([#270]). The `main` ruleset requires eight status checks to report
  — `pytest` on Python 3.10, 3.11 and 3.12, on Windows 3.12, and against a
  built frontend on 3.11; `ruff check`; `pnpm build + tsc + test`; and the
  raw-control-byte scan. A required check that a path filter kept from
  running never reports at all, which leaves the PR's merge button waiting
  forever — a docs-only PR would have been unmergeable. The `pull_request`
  path filters are dropped from `backend-test.yml` and `frontend-build.yml`;
  `byte-scan.yml` never had one, for a version of the same reason. The
  push-to-main triggers keep their filters, since nothing gates on those
  runs.

- **Issue and PR templates that ask for the graph up front** ([#141]).
  `.github/` had workflows and `RELEASING.md` but no issue forms and no PR
  template, and a bug report with no exported graph JSON attached is close to
  useless for reproduction — nothing on the issue-open path even asked for
  it. `bug_report.yml` makes that field required and front-loads it with a
  note pointing at the canvas toolbar's Export button, alongside CodefyUI
  version (`cdui --version` / `build-info.json`), install flavour (uv-only
  versus a dev install with pnpm), OS and Python, and an optional logs field
  pointing at `.codefyui_dev/server.log`. `feature_request.yml` is
  problem-first — what you cannot do today, and who runs into it — with the
  proposed shape optional. `config.yml` keeps `blank_issues_enabled: true`,
  because a lot of house issues here are free-form root-cause write-ups that
  fit no structured form, and adds contact links to CONTRIBUTING and the docs
  site. `PULL_REQUEST_TEMPLATE.md` spells out the closing-keyword negation
  trap explicitly — "does not close #N" still closes #N, so say "Part of #N
  (stays open)" — asks for the commands actually run as test evidence, and
  checklists DCO sign-off, the zh-TW docs and node-description twins, and no
  pictographic emoji. Nothing in CI validates issue-form YAML and this does
  not add a validator: the four files were checked against GitHub's
  issue-forms schema by hand and parsed with a structural assertion that
  every non-markdown body item carries a `type`, an `id` and a `label`.
  [#141] stays open — good-first-issue curation is handled separately.

## [2.2.0] — 2026-08-10

The release that makes a re-run mean something.

The headline is a correctness bug nobody had noticed: **a second Run of a
shipped training example did no training at all, and reported success.**
Measured on `plugins/foundations/examples/C2-5/MLP-MNIST-Training`, counting
real `TrainingLoop.execute()` calls across three runs against one cache: `1`,
`0`, `0`. Four of the six shipped graphs that train were affected, two of them
teaching-plugin examples students open in class. It stayed invisible because a
preset reported `completed` whether its contents ran or came from cache — both
halves of that are fixed here.

The rest divides into three: the same cache-correctness family (a hit must not
skip a side effect, a mutation, or a file write), a security pass driven by
CodefyUI now being evaluated for shared company servers rather than one
student's laptop, and the quality gates that stop the next round of this being
found by hand.

### Fixed

- **A path typed into a node parameter could overwrite the run database, and
  an unattended prune could delete a file it never wrote** ([#224]). One
  write-scoped rule — "stay inside the project data directory" — guarded both
  directions, and on a default install the database is inside that directory.

  *Write.* With the default `cdui start` and no `--project`, `PROJECT_DIR` is
  `None`, the project-mode derivation never runs, and `MODELS_DIR` stays
  `backend/data/models` — one level below `codefyui.db`. So `../codefyui.db`
  as a `CheckpointSaver` or `ModelSaver` path resolved to the live database
  and passed the guard, and a training run wrote a `.pt` payload over it. No
  plugin and no mislabelled row required. Project mode was never affected:
  there `MODELS_DIR` is `<project>/assets/models` and the database, which
  stays install-global, is outside the data root entirely. `ImageWriter`
  shares the same rule but was not reachable this way — it forces the file
  extension to match its `format`, so `../codefyui.db` was rewritten to
  `codefyui.png` and landed beside the database; what it could overwrite was
  any file under the data root ending in an image extension.

  *Delete.* `RunStore.prune` unlinks the file of every pruned artifact row
  whose `kind` is `checkpoint`. `kind` is a free-text column and the plugin
  API can log artifacts, so a row claiming `kind="checkpoint"` with a path
  pointing at anything else under the data root had that file removed by a
  background sweep, with no user action and no confirmation.

  Both now have their own rule, because they ask different questions. Writes
  stay permissive — the data directory is a node's to write into — minus
  CodefyUI's own storage: the database and its SQLite `-wal` / `-shm` /
  `-journal` sidecars, derived from `DB_PATH` at call time and compared with
  case folding so a differently-cased spelling cannot slip past on Windows.
  Deletes no longer trust the row at all: retention removes a file only where
  it can prove it wrote it — a generated checkpoint filename under
  `MODELS_DIR/interrupted/` or `MODELS_DIR/periodic/`, the only two places
  the interrupt and periodic writers put anything. Everything else is skipped
  and logged, and the row still goes either way.

  Nothing about ordinary use changes: checkpoints, saved models and written
  images work exactly as before in both modes, including to arbitrary
  sub-directories under the data root. A `CheckpointSaver` file the user named
  themselves was never touched by retention before and still is not.

- **Every request-body size cap could be walked past by chunking, and four
  routes had no cap at all** ([#265], [#242]). Three routes capped their body
  by comparing `Content-Length` to `MAX_RUN_BODY_BYTES`. A chunked request —
  `Transfer-Encoding: chunked` — declares no `Content-Length`, so all three
  checks were skipped in full by any client that chose to chunk. They were
  advisory, not enforcing, on every route that had one.

  Four more routes took a body with no cap at all (`POST /api/graph/save`,
  `/validate`, `/export`, `/api/presets/create`), and the four upload routes
  read the whole file into memory *before* comparing it to `MAX_UPLOAD_SIZE`,
  so a request far larger than the limit was buffered in full and only then
  refused.

  All of it is replaced by one mechanism that counts bytes as they arrive on
  the ASGI receive channel, so it holds whether or not a length was declared
  and covers every route rather than the three that remembered to ask. Two
  ceilings still apply and are resolved per path: `MAX_RUN_BODY_BYTES`
  (64 MB) everywhere, `MAX_UPLOAD_SIZE` (500 MB) on the upload routes.

  User-visible where it was not before: `POST /api/graph/save` with a 70 MB
  graph is now a 413. The 413 on `/api/graph/run/{name}` and
  `/api/apps/{slug}/invoke` keeps the 9-key envelope those routes promise, so
  clients generated from the per-app OpenAPI document are unaffected.
  WebSocket messages are unchanged — they are bounded by uvicorn's
  `ws_max_size` (16 MB) at the transport.

- **The second Run of a training graph did no training, and reported success**
  ([#253]). `TrainingLoop` inherited the default `cacheable = True`, and a
  cache hit replays a node's recorded outputs without calling it — so no
  weights were updated, no metrics were written, and the canvas said
  `completed` anyway. On four of the six shipped examples that train, run 2
  and run 3 executed the training loop zero times. Two of those are teaching
  plugin examples students open in class (`C2-5 MLP-MNIST-Training`,
  `C3-1 LeNet-MNIST-Training`). Change a hyperparameter, press Run, and the
  loss curve you get back is the previous run's, with nothing to tell you.

  The other two shipped training graphs were protected only by accident, and
  the accident has since been removed ([#259], below): their `ModelSaver` may
  only write under `./data`, `Dataset`'s cache fingerprint walked all of
  `./data`, so the write happened to invalidate the dataset. This fix does
  not depend on it, which is what let the walk be scoped.

  `SequentialModel` was the other half. It owns the weights `TrainingLoop`
  mutates, declared no inputs, and was cacheable — a root nothing could ever
  invalidate, so run 2 was handed run 1's *already trained* module. Making
  only `TrainingLoop` re-run would therefore have traded "no training at all"
  for "every run silently continues from the last run's weights", which is
  arguably worse because the numbers still look plausible. It now carries
  `StatefulModuleMixin` like every other weight-owning node, so **Settings →
  Training Behavior → Persist weights between runs** and **Reset all weights
  now** decide which of the two happens, and the node writes which one it did
  to its Log tab on every run.

  Also fixes a latent engine race this exposed: nodes at one topological
  level run concurrently on an unseeded run and shared one mutable
  `current_node_id`, so a node's persisted weights could be filed under a
  concurrent sibling's node id — out of reach of "Reset all weights now".
  Each node now gets its own view of that field.

- **A learning-rate schedule whose length did not match the run said nothing**
  ([#252]). `TrainingLoop` steps the scheduler once per epoch, so every
  cycle-length parameter on `LRScheduler` counts epochs — while PyTorch counts
  batches for several of the same parameters, and nothing reconciled the two.
  A schedule could therefore be entirely wrong without one thing going red: no
  exception, no warning, a loss curve that looks normal, and an accuracy a few
  points short.

  Worst was `OneCycleLR.total_steps`, whose default of 1000 is a plausible
  batch count and an impossible epoch count: at 20 epochs the run traverses 2%
  of the cycle, so the learning rate warms up and never anneals — for a user
  who changed nothing. `CosineAnnealingLR.T_max` disagreeing with
  `TrainingLoop.epochs` is the same trap one step less silent.

  `TrainingLoop` now compares the two before the first epoch runs and says so
  in the server log, in the run log the Runs panel reads back, and in the
  canvas Log tab. Advisory only: it never changes the schedule and never fails
  the run, because a truncated schedule is a legitimate choice. The default of
  1000 is deliberately unchanged — a new default would rewrite what every
  already-saved graph does, silently, on update. `CosineAnnealingWarmRestarts`
  is inverted rather than exempt: it reuses the same value as `T_0`, where
  equality would mean no restart ever happens.

- **A cache hit skipped the mutation that was the node's whole point**
  ([#254]). [#253] fixed the case where the mutated thing was the weights a
  training loop updates. Five more nodes are handed a live `model` or
  `optimizer`, write into it, and hand it back — and a cache hit returns
  their recorded outputs without calling them, so the write never happens
  while the node reports success. Measured across three runs against one
  shared cache, each node ran once and then not at all:

  - `ModelLoader` — "load pretrained weights, then fine-tune" quietly became
    one long run: the file's weights reached training only on run 1
    (0.05 → 0.085 → 0.157).
  - `CheckpointLoader` — the resume did not happen; the model kept whatever
    the previous run had left on it.
  - `LRScheduler` — `TrainingLoop` received a scheduler already at the end of
    the schedule it ran last time. With `StepLR(step_size=1, gamma=0.1)` over
    two epochs it saw learning rates 0.1, then 0.001, then 1e-05.
  - `EvaluateModel` — one `eval_accuracy` point logged across three runs, so
    the chart was empty on runs the canvas called successful.
  - `Inference` — the prediction of a network that had since been trained
    further.

  All five are now `cacheable = False`, and so are `Optimizer`, `DQN`, `PPO`
  and `RewardModel`: those four hand out a live model or optimizer with no
  input that could ever invalidate them, which is what made the five
  reachable in the first place — `DQN`, `PPO` and `RewardModel` are
  `SequentialModel`'s [#253] bug one package over.

  This does take back the `cacheable = True` that [#144] gave `ModelLoader`
  and `CheckpointLoader`, and it costs less than that sounds. Opting out
  propagates downstream, and both take their model from a weight-owning
  node, which is already non-cacheable — measured on that shape, both
  executed on all three runs *before* this change. [#144]'s fingerprint
  mechanism is untouched and still serves `CSVReader`, `FileReader`,
  `ImageReader`, `ImageBatchReader`, `Dataset` and `ImageFolderDataset`.

  Two registry-wide invariants now hold the line: no cacheable node may hand
  out a `MODEL` or `OPTIMIZER`, and no cacheable node's `execute` may record
  a metric or write a checkpoint. The hand audit found five nodes; the
  invariants find the next one.

- **Resuming a checkpoint could throw away its learning-rate schedule
  silently** ([#149]). `CheckpointLoader.lr_scheduler` is an optional input.
  Leave it unwired and a checkpoint that stores the schedule's position has
  nothing to restore it into, so the position is discarded and the schedule
  is rebuilt by replaying epochs instead. For `StepLR` or
  `CosineAnnealingLR` that replay is exact; for a metric-driven
  `ReduceLROnPlateau` it cannot be — measured on an 8-epoch checkpoint whose
  last five epochs were a plateau, `best` and `num_bad_epochs` came back as
  `inf`/`0` instead of `0.8`/`5`, postponing indefinitely a decay that was
  one epoch away. It was reported at INFO, i.e. nowhere a canvas user looks.

  Both halves are now advisories on all three surfaces [#252] built —
  server log, the run log the Runs panel reads back, and the node's Log tab:
  `CheckpointLoader` says it is discarding a stored schedule position and
  names the input to connect, and `TrainingLoop` says when it could not put
  a schedule back where it was. Advisory, never fatal.

  The mechanism this issue was filed for — a scheduler built on a restored
  optimizer starting from a decayed `base_lrs` — does not occur, and the
  measurements are on the issue. `initial_lr` survives an optimizer state
  round trip and `LRScheduler.__init__` reads it with `setdefault`; the
  `initial_lrs` checkpoint key added since makes that independent of torch's
  behaviour rather than dependent on it.

- **`Dataset` re-read itself whenever anything else under `data_dir`
  changed** ([#259]). The cache fingerprint walked the whole directory
  recursively. In a project directory every dataset shares one
  `assets/data/`, so downloading a second dataset invalidated the first, and
  a large tree paid a full recursive stat every run whether or not that
  dataset had moved — the opposite of what [#144] restored the caching for.
  It is now scoped to the directory the dataset itself lives in (`MNIST/`,
  `cifar-10-batches-py/`, and so on), read off torchvision's own class
  attributes so an upstream rename is a changed answer rather than a
  fingerprint that covers nothing. An unrecognised name still walks the tree,
  because over-invalidation costs a re-read and under-invalidation costs a
  wrong experiment.

  This was blocked on [#253], because the over-invalidation was the only
  thing keeping the shipped `ModelSaver` graphs from skipping training
  entirely: the saver may only write under `./data`, and that write dirtied
  the dataset's key. Measured on three shipped graphs run three times each
  against one shared cache, counting real `TrainingLoop.execute()` calls:
  1/1/1 on all three, with the dataset now a cache hit on runs 2 and 3.

### Changed

- **The declared torch floor is 2.5, up from 2.0.0** ([#252]). It is the
  version the code already assumed: `torch.OutOfMemoryError` arrived there, and
  the OOM classifier had been carrying a second lookup for the pre-2.5 spelling
  that nothing exercised. That branch is gone; the message match stays, since
  it is how MPS and out-of-tree backends report an OOM on any torch. Installs
  on torch 2.0-2.4 are no longer supported.

### Security

- **A SECRET param typed into a graph was written in clear text into the run
  database** ([#251]). Every other path that persists a graph already scrubbed
  SECRET values — save, export, publish pre-flight, preset creation, Python
  codegen — but the run path wrote `exec_runs.graph_snapshot` exactly as
  submitted. An API key typed into an `LLMChat` node therefore landed verbatim
  in the shared SQLite file, and run history is pruned by COUNT (the newest
  200), not by age, so on a quiet install it never aged out. The column is not
  reachable over the API, so this was a leak at rest: in the database file, in
  any backup of it, and in any copy of the install tree.

  The snapshot is now stored scrubbed. A queued run's secrets are held in
  process memory keyed by run id and re-injected when the run is promoted off
  the queue, so a queued graph still executes with the key its submitter typed
  and nothing changes for the user. Holding them in memory is safe for one
  specific reason: the queue is in memory too, and `recover_interrupted`
  retires every `queued` row a dead process left behind — so a snapshot can
  only ever be read back by the same process that wrote it, which is exactly
  how long the values are kept.

  Startup also sweeps values written by older builds out of finished runs and
  logs how many it removed, and the connection now sets `PRAGMA
  secure_delete=ON` so a deleted page is zeroed instead of being recycled with
  its contents intact. That second part matters more than it looks, and it
  covers both statements: retention DELETEs old runs continuously, and a
  shrinking UPDATE — which is exactly what blanking a secret out of a stored
  graph is — releases overflow pages, so the sweep above depends on the pragma
  too. Without it, measurement put the old bytes in the main database file in
  both cases. Cost is unmeasurable at this project's write volume (write
  throughput inside noise; about 1 ms on a prune of 40 runs, 1k events and 4k
  metric rows).

  **One window remains, and it is the reason to rotate.** Runs that retention
  had already pruned *before* you upgrade are beyond both fixes: the rows are
  gone, so the sweep cannot reach them, and on the old build their freed pages
  kept the key until a `VACUUM`. If you ran a graph carrying a SECRET param on
  an earlier version, rotate that key. For anything written from here on there
  is no such caveat.

- **Documented that ambient credentials are instance-wide** ([#251]). A new
  [Shared Instances](https://docs.codefyui.com/usage/shared-instances) page
  states what a shared box actually shares: once one person completes the
  ChatGPT sign-in every graph bills to their personal account and anyone can
  sign them out, an `LLMChat` node with an empty key silently spends whatever
  is in `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`, and `KaggleDataset` uses the
  service account's credentials. No behaviour changed — this is correct for a
  single-user install, and the point is that nothing said so.

## [2.1.1] — 2026-08-08

A small release cut for one reason: the CSVReader file picker landed on `main`
two commits after the 2.1.0 tag, so nobody running a released version had it.
The textbook's I1-1 lab instructs students to upload `grades.csv` through that
picker, which made the instructions false for every installed copy. Shipping it
is the fix.

### Added

- **`CSVReader` gets a file picker, like `ImageReader` already had** ([#239],
  contributed by [@oyea0801]). `path` was a free-text field defaulting to
  `data/samples/iris.csv`, so using your own CSV meant knowing where CodefyUI
  keeps its data directory and typing a path relative to it. It is now a
  dropdown plus an upload button: pick the file off your machine and it stays
  in the dropdown for every later graph. The default is now empty — a starter
  graph should not name a file that only exists on the author's computer.
  Adds `/api/files` for listing and uploading data files.

  The eight shipped example graphs that read a CSV all set `path` explicitly
  with a directory component, so the changed default does not affect them.

### Fixed

- **The release guide gave advice that was wrong in one detail** ([#241]).
  It said `git tag -m "..."` was unaffected by the comment-stripping that eats
  markdown headings from tag annotations. It is not — `-m` loses them exactly
  as `-F` does, verified both ways. Only `--cleanup=verbatim` preserves them.

## [2.1.0] — 2026-08-06

A classroom-readiness release. The headline items are not new features: they
are the things that stopped a room full of students from getting started at
all, several of which had been failing silently.

### Security

- **The install and update path pointed at a repository the project no longer
  owns.** `install.sh`, `install.ps1`, `scripts/dev.py` and the two README
  one-liners all fetched from `treeleaves30760/CodefyUI`, which survived only
  on a GitHub rename redirect. That redirect dies permanently the moment
  anyone creates a repo at the old path, and the old owner name stays
  claimable — at which point every install and every `cdui update` would clone
  and unpack `frontend-dist.tar.gz` from a repository the maintainer does not
  control, with no signature or checksum verification anywhere in the path.
  All 54 references repointed, and a test now asserts the four copies agree
  and that no tracked file names the old owner. ([#231])
- Closed three bypasses in the plugin and custom-node AST gate: `import nt` /
  `import posix` (the C-level modules `os` itself imports from and re-exports —
  neither had ever been enumerated), a skip-directory scan gap, and an
  allowlisted-library attribute escape. ([#221])

### Added

- A real design-token layer (`src/styles/tokens.css`) with a contrast gate that
  runs as the first step of `pnpm build`. There was no token layer at all
  before: 69 of 142 measured elements failed WCAG AA, 70 rendered under 13px,
  and the welcome screen's own headline measured 2.66:1. Node titles sat between
  1.85:1 and 2.69:1 on twelve of the fourteen categories — on every node, in
  every graph. Now 2 of 125 fail, and both are disabled controls, which SC 1.4.3
  exempts. ([#229])
- `cdui --version`, a `version` field on `/api/health`, and the version in the
  OpenAPI document. Nothing reported a version before, so a bug report from a
  classroom could not say which build it came from. A test now asserts the three
  hand-edited version fields agree. ([#236])
- `cdui plugin list` and the `cdui start` banner now name built-in packs that
  shipped on disk but were never installed. A release can add a pack and
  `cdui update` places its files, but the server loads only what the lockfile
  records — so the pack is fully installable and completely invisible.
  Measured on a real install: all five current packs were uninstalled while the
  superseded `c1`–`c6` remained. Discoverability only; nothing is auto-enabled.
  ([#233])
- This changelog, and a "Before you tag" section in `RELEASING.md`. ([#237])
- Periodic checkpointing on `TrainingLoop` (`checkpoint_every`), so a run killed
  by SIGKILL, an OOM kill or a restart keeps its completed epochs instead of
  losing all of them. Checkpoints were previously written only after the loop
  returned, or on a cooperative stop that needs the process alive. ([#226])
- Per-epoch `val_accuracy` and a `monitor` option for early stopping.
  `TrainingLoop` recorded six metric series and not one of them was accuracy, so
  the curve people actually read for a classifier did not exist. ([#218])

### Fixed

- **Serving the editor on a LAN address rendered a blank page.** `generateId()`
  called `crypto.randomUUID()` unguarded; that API is secure-context only, so
  it is `undefined` over plain HTTP — exactly `cdui start --host <lan-ip>`, the
  way one machine is pointed at a room. The call happens during module
  evaluation, so `createRoot().render()` was never reached and `<div id="root">`
  stayed empty, with only a console `TypeError` to show for it. The teacher saw
  a working URL; every student saw white. ([#230])
- **A shared GPU machine trained every student on the CPU.** The global device
  fell back to `cpu` for anyone who had never opened Settings, while the backend
  already computed the best available device and served it — the frontend simply
  never read that field. An explicit choice, including an explicit `cpu`, still
  wins. ([#235])
- **The beginner-friendly error messages had never run in production.** Every
  rule in `friendlyError` matched a `KeyError:` / `ValueError:` prefix, but the
  backend sends `str(exc)`, which never contains the class name —
  `str(KeyError('tensor'))` is `"'tensor'"`. The tests passed because they fed
  it strings the backend cannot emit. A student who forgot a connection saw the
  literal text `'tensor'`. The exception class now travels as its own field, and
  the messages are localized. Added the most common first-CNN mistake, which
  appeared nowhere: `mat1 and mat2 shapes cannot be multiplied` now names the
  two numbers and which one to change. ([#234])
- The plugin catalog advertised fourteen nodes that no pack installs — `deep`
  claimed twelve and ships five, `rl` claimed four and ships one. `cdui plugin
  search` prints that prose verbatim, so it is where a student learns what to
  type into a palette that then returns nothing. ([#232])
- `cdui` could hang forever on a locked-down network: `_ensure_uv()` runs before
  every command and its installer had no timeout, so a network that drops
  packets was indistinguishable from a slow one. Now bounded, with an error that
  names the ways out. ([#231])
- `LRScheduler`'s epoch units are now stated where the mistake is made. The
  scheduler steps once per epoch, so `T_max` should normally equal
  `TrainingLoop.epochs` — the two live on different nodes with nothing between
  them, and getting it wrong costs a few points of accuracy while looking like
  an architecture problem. Documented rather than enforced, since a truncated
  schedule is legitimate and `CosineAnnealingWarmRestarts` reuses the same value
  as `T_0`, where equality would mean no restart ever happens. ([#238])
- `GET /api/execution/outputs/...` returned 500 for any tensor containing NaN or
  Inf, taking the inspector's I/O tab down with it — Starlette renders with
  `allow_nan=False`. Also: writers that always write, content-aware cache keys,
  and a validate/execute agreement. ([#225])
- A graph submitted with `{"device": "cuda"}` trained on the GPU and then
  silently evaluated on the CPU: `EvaluateModel.device` was the one selector in
  the training path that could not follow the run device. ([#212])
- Delete removed the last-*clicked* node rather than the one on screen, because
  the store's `selectedNodeId` and React Flow's per-node `selected` flag were two
  competing sources of truth. Also: log attribution to the event's own tab, an
  untranslated `Cancel` in every dialog, and a silent IndexedDB→localStorage
  fallback that brought back the 5 MB ceiling unannounced. ([#213])
- Layer-editor auto-layout was all-or-nothing: one node with a position turned
  the gate off and the other sixty-nine stacked at the origin, which reads as
  data loss rather than a layout bug. ([#214])

### Internal

- Test and CI hygiene: fixture paths (eight tests errored when pytest ran from
  the repo root, which is how the contribution docs invoke it), test isolation, a
  byte-scan guard, and two deflaked timing tests. ([#217])

## Released

Notes for these live in their GitHub release, written as the tag annotation:

| Version | Date | Notes |
|---|---|---|
| 2.1.0 | 2026-08-06 | [release](https://github.com/CodefyUI/CodefyUI/releases/tag/2.1.0) |
| 2.0.0 | 2026-08-05 | [release](https://github.com/CodefyUI/CodefyUI/releases/tag/2.0.0) |
| 1.4.2 | 2026-07-20 | [release](https://github.com/CodefyUI/CodefyUI/releases/tag/1.4.2) |
| 1.4.1 | 2026-07-20 | [release](https://github.com/CodefyUI/CodefyUI/releases/tag/1.4.1) |
| 1.4.0 | 2026-07-18 | [release](https://github.com/CodefyUI/CodefyUI/releases/tag/1.4.0) |
| 1.3.0 | 2026-06-13 | [release](https://github.com/CodefyUI/CodefyUI/releases/tag/1.3.0) |
| 1.2.1 | 2026-06-04 | [release](https://github.com/CodefyUI/CodefyUI/releases/tag/1.2.1) |
| 1.2.0 | 2026-06-02 | [release](https://github.com/CodefyUI/CodefyUI/releases/tag/1.2.0) |
| 1.1.2 | 2026-06-02 | [release](https://github.com/CodefyUI/CodefyUI/releases/tag/1.1.2) |
| 1.1.1 | 2026-06-02 | [release](https://github.com/CodefyUI/CodefyUI/releases/tag/1.1.1) |
| 1.1.0 | 2026-06-01 | [release](https://github.com/CodefyUI/CodefyUI/releases/tag/1.1.0) |
| 1.0.3 | 2026-05-05 | [release](https://github.com/CodefyUI/CodefyUI/releases/tag/1.0.3) |
| 1.0.2 | 2026-05-05 | [release](https://github.com/CodefyUI/CodefyUI/releases/tag/1.0.2) |
| 1.0.1 | 2026-05-05 | [release](https://github.com/CodefyUI/CodefyUI/releases/tag/1.0.1) |
| 1.0.0 | 2026-05-05 | [release](https://github.com/CodefyUI/CodefyUI/releases/tag/1.0.0) |

Release candidates before 1.0.0 are on the
[releases page](https://github.com/CodefyUI/CodefyUI/releases).

[#139]: https://github.com/CodefyUI/CodefyUI/issues/139
[#212]: https://github.com/CodefyUI/CodefyUI/pull/212
[#213]: https://github.com/CodefyUI/CodefyUI/pull/213
[#214]: https://github.com/CodefyUI/CodefyUI/pull/214
[#217]: https://github.com/CodefyUI/CodefyUI/pull/217
[#218]: https://github.com/CodefyUI/CodefyUI/pull/218
[#221]: https://github.com/CodefyUI/CodefyUI/pull/221
[#225]: https://github.com/CodefyUI/CodefyUI/pull/225
[#226]: https://github.com/CodefyUI/CodefyUI/pull/226
[#229]: https://github.com/CodefyUI/CodefyUI/pull/229
[#230]: https://github.com/CodefyUI/CodefyUI/pull/230
[#231]: https://github.com/CodefyUI/CodefyUI/pull/231
[#232]: https://github.com/CodefyUI/CodefyUI/pull/232
[#233]: https://github.com/CodefyUI/CodefyUI/pull/233
[#234]: https://github.com/CodefyUI/CodefyUI/pull/234
[#235]: https://github.com/CodefyUI/CodefyUI/pull/235
[#236]: https://github.com/CodefyUI/CodefyUI/pull/236
[#237]: https://github.com/CodefyUI/CodefyUI/pull/237
[#238]: https://github.com/CodefyUI/CodefyUI/pull/238
[#239]: https://github.com/CodefyUI/CodefyUI/pull/239
[#241]: https://github.com/CodefyUI/CodefyUI/pull/241
[#144]: https://github.com/CodefyUI/CodefyUI/issues/144
[#149]: https://github.com/CodefyUI/CodefyUI/issues/149
[#252]: https://github.com/CodefyUI/CodefyUI/pull/252
[#251]: https://github.com/CodefyUI/CodefyUI/issues/251
[#253]: https://github.com/CodefyUI/CodefyUI/issues/253
[#254]: https://github.com/CodefyUI/CodefyUI/issues/254
[#259]: https://github.com/CodefyUI/CodefyUI/issues/259
[#242]: https://github.com/CodefyUI/CodefyUI/issues/242
[#265]: https://github.com/CodefyUI/CodefyUI/issues/265
[#196]: https://github.com/CodefyUI/CodefyUI/issues/196
[#197]: https://github.com/CodefyUI/CodefyUI/issues/197
[#189]: https://github.com/CodefyUI/CodefyUI/issues/189
[#190]: https://github.com/CodefyUI/CodefyUI/issues/190
[#193]: https://github.com/CodefyUI/CodefyUI/issues/193
[#224]: https://github.com/CodefyUI/CodefyUI/issues/224
[#272]: https://github.com/CodefyUI/CodefyUI/pull/272
[#274]: https://github.com/CodefyUI/CodefyUI/issues/274
[#275]: https://github.com/CodefyUI/CodefyUI/issues/275
[#222]: https://github.com/CodefyUI/CodefyUI/issues/222
[#277]: https://github.com/CodefyUI/CodefyUI/issues/277
[#186]: https://github.com/CodefyUI/CodefyUI/issues/186
[#283]: https://github.com/CodefyUI/CodefyUI/issues/283
[#285]: https://github.com/CodefyUI/CodefyUI/issues/285
[#289]: https://github.com/CodefyUI/CodefyUI/issues/289
[#290]: https://github.com/CodefyUI/CodefyUI/issues/290
[#291]: https://github.com/CodefyUI/CodefyUI/issues/291
[#288]: https://github.com/CodefyUI/CodefyUI/issues/288
[#292]: https://github.com/CodefyUI/CodefyUI/issues/292
[#175]: https://github.com/CodefyUI/CodefyUI/issues/175
[#348]: https://github.com/CodefyUI/CodefyUI/issues/348
[#200]: https://github.com/CodefyUI/CodefyUI/issues/200
[#141]: https://github.com/CodefyUI/CodefyUI/issues/141
[#148]: https://github.com/CodefyUI/CodefyUI/issues/148
[#162]: https://github.com/CodefyUI/CodefyUI/issues/162
[#270]: https://github.com/CodefyUI/CodefyUI/issues/270
[#297]: https://github.com/CodefyUI/CodefyUI/issues/297
[#298]: https://github.com/CodefyUI/CodefyUI/issues/298
[#299]: https://github.com/CodefyUI/CodefyUI/issues/299
[#300]: https://github.com/CodefyUI/CodefyUI/issues/300
[#308]: https://github.com/CodefyUI/CodefyUI/issues/308
[#309]: https://github.com/CodefyUI/CodefyUI/issues/309
[#310]: https://github.com/CodefyUI/CodefyUI/issues/310
[#311]: https://github.com/CodefyUI/CodefyUI/issues/311
[#312]: https://github.com/CodefyUI/CodefyUI/issues/312
[#316]: https://github.com/CodefyUI/CodefyUI/issues/316
[#331]: https://github.com/CodefyUI/CodefyUI/issues/331
[#332]: https://github.com/CodefyUI/CodefyUI/pull/332
[#338]: https://github.com/CodefyUI/CodefyUI/pull/338
[#346]: https://github.com/CodefyUI/CodefyUI/pull/346
[#347]: https://github.com/CodefyUI/CodefyUI/pull/347
[#350]: https://github.com/CodefyUI/CodefyUI/pull/350
[#352]: https://github.com/CodefyUI/CodefyUI/pull/352
[#354]: https://github.com/CodefyUI/CodefyUI/pull/354
[#355]: https://github.com/CodefyUI/CodefyUI/pull/355
[#356]: https://github.com/CodefyUI/CodefyUI/pull/356
[#357]: https://github.com/CodefyUI/CodefyUI/pull/357
[#359]: https://github.com/CodefyUI/CodefyUI/pull/359
[#360]: https://github.com/CodefyUI/CodefyUI/issues/360
[#380]: https://github.com/CodefyUI/CodefyUI/issues/380
[#386]: https://github.com/CodefyUI/CodefyUI/issues/386
[#387]: https://github.com/CodefyUI/CodefyUI/issues/387
[#390]: https://github.com/CodefyUI/CodefyUI/issues/390
[#371]: https://github.com/CodefyUI/CodefyUI/pull/371
[#372]: https://github.com/CodefyUI/CodefyUI/issues/372
[#305]: https://github.com/CodefyUI/CodefyUI/issues/305
[#323]: https://github.com/CodefyUI/CodefyUI/issues/323
[#324]: https://github.com/CodefyUI/CodefyUI/issues/324
[#325]: https://github.com/CodefyUI/CodefyUI/issues/325
[#337]: https://github.com/CodefyUI/CodefyUI/issues/337
[#341]: https://github.com/CodefyUI/CodefyUI/issues/341
[#266]: https://github.com/CodefyUI/CodefyUI/issues/266
[#362]: https://github.com/CodefyUI/CodefyUI/pull/362
[#365]: https://github.com/CodefyUI/CodefyUI/issues/365
[#366]: https://github.com/CodefyUI/CodefyUI/issues/366
[#367]: https://github.com/CodefyUI/CodefyUI/issues/367
[#369]: https://github.com/CodefyUI/CodefyUI/pull/369
[#342]: https://github.com/CodefyUI/CodefyUI/issues/342
[#400]: https://github.com/CodefyUI/CodefyUI/issues/400
[#396]: https://github.com/CodefyUI/CodefyUI/issues/396
[#398]: https://github.com/CodefyUI/CodefyUI/issues/398
[#140]: https://github.com/CodefyUI/CodefyUI/issues/140
[#420]: https://github.com/CodefyUI/CodefyUI/issues/420
[#486]: https://github.com/CodefyUI/CodefyUI/issues/486
[#482]: https://github.com/CodefyUI/CodefyUI/issues/482
[#415]: https://github.com/CodefyUI/CodefyUI/issues/415
[#401]: https://github.com/CodefyUI/CodefyUI/issues/401
[#507]: https://github.com/CodefyUI/CodefyUI/issues/507
[#429]: https://github.com/CodefyUI/CodefyUI/issues/429
[#485]: https://github.com/CodefyUI/CodefyUI/issues/485
[#483]: https://github.com/CodefyUI/CodefyUI/issues/483
[#416]: https://github.com/CodefyUI/CodefyUI/issues/416
[#462]: https://github.com/CodefyUI/CodefyUI/issues/462
[#523]: https://github.com/CodefyUI/CodefyUI/issues/523
[#529]: https://github.com/CodefyUI/CodefyUI/pull/529
[#520]: https://github.com/CodefyUI/CodefyUI/issues/520
[#519]: https://github.com/CodefyUI/CodefyUI/issues/519
[#526]: https://github.com/CodefyUI/CodefyUI/issues/526
[#501]: https://github.com/CodefyUI/CodefyUI/issues/501
[#506]: https://github.com/CodefyUI/CodefyUI/issues/506
[#525]: https://github.com/CodefyUI/CodefyUI/issues/525
[#504]: https://github.com/CodefyUI/CodefyUI/issues/504
[#490]: https://github.com/CodefyUI/CodefyUI/issues/490
[#524]: https://github.com/CodefyUI/CodefyUI/issues/524
[#531]: https://github.com/CodefyUI/CodefyUI/pull/531
[#503]: https://github.com/CodefyUI/CodefyUI/issues/503
[#488]: https://github.com/CodefyUI/CodefyUI/issues/488
[#413]: https://github.com/CodefyUI/CodefyUI/issues/413
[#461]: https://github.com/CodefyUI/CodefyUI/issues/461
[CodefyUI-Plugin-Official#5]: https://github.com/CodefyUI/CodefyUI-Plugin-Official/pull/5
[#399]: https://github.com/CodefyUI/CodefyUI/issues/399
[#246]: https://github.com/CodefyUI/CodefyUI/issues/246
[#343]: https://github.com/CodefyUI/CodefyUI/issues/343
[#344]: https://github.com/CodefyUI/CodefyUI/issues/344
[#538]: https://github.com/CodefyUI/CodefyUI/pull/538
[#505]: https://github.com/CodefyUI/CodefyUI/issues/505
[#537]: https://github.com/CodefyUI/CodefyUI/pull/537
[@oyea0801]: https://github.com/oyea0801
[@latteine1217]: https://github.com/latteine1217
[#487]: https://github.com/CodefyUI/CodefyUI/issues/487
[#541]: https://github.com/CodefyUI/CodefyUI/issues/541
[#397]: https://github.com/CodefyUI/CodefyUI/issues/397
[#489]: https://github.com/CodefyUI/CodefyUI/issues/489
[#521]: https://github.com/CodefyUI/CodefyUI/issues/521
[#550]: https://github.com/CodefyUI/CodefyUI/issues/550
[#551]: https://github.com/CodefyUI/CodefyUI/issues/551
[#552]: https://github.com/CodefyUI/CodefyUI/issues/552
[#553]: https://github.com/CodefyUI/CodefyUI/issues/553
[#554]: https://github.com/CodefyUI/CodefyUI/issues/554
[#555]: https://github.com/CodefyUI/CodefyUI/issues/555
[#556]: https://github.com/CodefyUI/CodefyUI/issues/556
[#557]: https://github.com/CodefyUI/CodefyUI/issues/557
[#558]: https://github.com/CodefyUI/CodefyUI/issues/558
[#559]: https://github.com/CodefyUI/CodefyUI/issues/559
[#560]: https://github.com/CodefyUI/CodefyUI/issues/560
[#561]: https://github.com/CodefyUI/CodefyUI/issues/561
[#575]: https://github.com/CodefyUI/CodefyUI/issues/575
[#576]: https://github.com/CodefyUI/CodefyUI/issues/576
[#577]: https://github.com/CodefyUI/CodefyUI/issues/577
[#578]: https://github.com/CodefyUI/CodefyUI/issues/578
[#579]: https://github.com/CodefyUI/CodefyUI/issues/579
[#580]: https://github.com/CodefyUI/CodefyUI/issues/580
[#581]: https://github.com/CodefyUI/CodefyUI/issues/581
[#582]: https://github.com/CodefyUI/CodefyUI/issues/582
[#583]: https://github.com/CodefyUI/CodefyUI/issues/583
[#584]: https://github.com/CodefyUI/CodefyUI/issues/584
[#585]: https://github.com/CodefyUI/CodefyUI/issues/585
[#586]: https://github.com/CodefyUI/CodefyUI/issues/586
[#587]: https://github.com/CodefyUI/CodefyUI/issues/587
[#588]: https://github.com/CodefyUI/CodefyUI/issues/588
[#589]: https://github.com/CodefyUI/CodefyUI/issues/589
[#591]: https://github.com/CodefyUI/CodefyUI/issues/591
[#607]: https://github.com/CodefyUI/CodefyUI/issues/607
[#613]: https://github.com/CodefyUI/CodefyUI/issues/613
[#614]: https://github.com/CodefyUI/CodefyUI/issues/614
[#606]: https://github.com/CodefyUI/CodefyUI/issues/606
[#611]: https://github.com/CodefyUI/CodefyUI/issues/611
[#615]: https://github.com/CodefyUI/CodefyUI/issues/615
[#608]: https://github.com/CodefyUI/CodefyUI/issues/608
[#612]: https://github.com/CodefyUI/CodefyUI/issues/612
[#616]: https://github.com/CodefyUI/CodefyUI/issues/616
[#605]: https://github.com/CodefyUI/CodefyUI/issues/605
[#609]: https://github.com/CodefyUI/CodefyUI/issues/609
[#617]: https://github.com/CodefyUI/CodefyUI/issues/617
[#610]: https://github.com/CodefyUI/CodefyUI/issues/610
[#562]: https://github.com/CodefyUI/CodefyUI/issues/562
[#657]: https://github.com/CodefyUI/CodefyUI/issues/657
[Unreleased]: https://github.com/CodefyUI/CodefyUI/compare/3.5.0...main
[3.5.0]: https://github.com/CodefyUI/CodefyUI/compare/3.4.0...3.5.0
[3.4.0]: https://github.com/CodefyUI/CodefyUI/compare/3.3.0...3.4.0
[3.3.0]: https://github.com/CodefyUI/CodefyUI/compare/3.2.0...3.3.0
[3.2.0]: https://github.com/CodefyUI/CodefyUI/compare/3.1.1...3.2.0
[3.1.1]: https://github.com/CodefyUI/CodefyUI/compare/3.1.0...3.1.1
[3.1.0]: https://github.com/CodefyUI/CodefyUI/compare/3.0.2...3.1.0
[3.0.2]: https://github.com/CodefyUI/CodefyUI/compare/3.0.1...3.0.2
[3.0.1]: https://github.com/CodefyUI/CodefyUI/compare/3.0.0...3.0.1
[3.0.0]: https://github.com/CodefyUI/CodefyUI/compare/3.0.0rc2...3.0.0
[3.0.0rc2]: https://github.com/CodefyUI/CodefyUI/compare/3.0.0rc1...3.0.0rc2
[3.0.0rc1]: https://github.com/CodefyUI/CodefyUI/compare/2.10.0...3.0.0rc1
[2.10.0]: https://github.com/CodefyUI/CodefyUI/compare/2.9.1...2.10.0
[2.9.1]: https://github.com/CodefyUI/CodefyUI/compare/2.9.0...2.9.1
[2.9.0]: https://github.com/CodefyUI/CodefyUI/compare/2.8.9...2.9.0
[2.8.9]: https://github.com/CodefyUI/CodefyUI/compare/2.8.8...2.8.9
[2.8.8]: https://github.com/CodefyUI/CodefyUI/compare/2.8.7...2.8.8
[2.8.7]: https://github.com/CodefyUI/CodefyUI/compare/2.8.6...2.8.7
[2.8.6]: https://github.com/CodefyUI/CodefyUI/compare/2.8.5...2.8.6
[2.8.5]: https://github.com/CodefyUI/CodefyUI/compare/2.8.4...2.8.5
[2.8.4]: https://github.com/CodefyUI/CodefyUI/compare/2.8.3...2.8.4
[2.8.3]: https://github.com/CodefyUI/CodefyUI/compare/2.8.2...2.8.3
[2.8.2]: https://github.com/CodefyUI/CodefyUI/compare/2.8.1...2.8.2
[2.8.1]: https://github.com/CodefyUI/CodefyUI/compare/2.8.0...2.8.1
[2.8.0]: https://github.com/CodefyUI/CodefyUI/compare/2.7.2...2.8.0
[2.7.2]: https://github.com/CodefyUI/CodefyUI/compare/2.7.1...2.7.2
[2.7.1]: https://github.com/CodefyUI/CodefyUI/compare/2.7.0...2.7.1
[2.7.0]: https://github.com/CodefyUI/CodefyUI/compare/2.6.0...2.7.0
[2.6.0]: https://github.com/CodefyUI/CodefyUI/compare/2.5.0...2.6.0
[2.5.0]: https://github.com/CodefyUI/CodefyUI/compare/2.4.1...2.5.0
[2.4.1]: https://github.com/CodefyUI/CodefyUI/compare/2.4.0...2.4.1
[2.4.0]: https://github.com/CodefyUI/CodefyUI/compare/2.3.0...2.4.0
[2.3.0]: https://github.com/CodefyUI/CodefyUI/compare/2.2.0...2.3.0
[2.2.0]: https://github.com/CodefyUI/CodefyUI/compare/2.1.1...2.2.0
[2.1.1]: https://github.com/CodefyUI/CodefyUI/compare/2.1.0...2.1.1
[2.1.0]: https://github.com/CodefyUI/CodefyUI/compare/2.0.0...2.1.0
[#655]: https://github.com/CodefyUI/CodefyUI/issues/655
[#656]: https://github.com/CodefyUI/CodefyUI/issues/656
[#658]: https://github.com/CodefyUI/CodefyUI/issues/658
[#665]: https://github.com/CodefyUI/CodefyUI/issues/665
[#666]: https://github.com/CodefyUI/CodefyUI/issues/666
[#667]: https://github.com/CodefyUI/CodefyUI/issues/667
[#671]: https://github.com/CodefyUI/CodefyUI/issues/671
[#673]: https://github.com/CodefyUI/CodefyUI/issues/673
[#675]: https://github.com/CodefyUI/CodefyUI/issues/675
[#678]: https://github.com/CodefyUI/CodefyUI/issues/678
[#679]: https://github.com/CodefyUI/CodefyUI/issues/679
[#680]: https://github.com/CodefyUI/CodefyUI/issues/680
[#681]: https://github.com/CodefyUI/CodefyUI/issues/681
[#682]: https://github.com/CodefyUI/CodefyUI/issues/682
[#683]: https://github.com/CodefyUI/CodefyUI/issues/683
[#684]: https://github.com/CodefyUI/CodefyUI/issues/684
[#685]: https://github.com/CodefyUI/CodefyUI/issues/685
[#686]: https://github.com/CodefyUI/CodefyUI/issues/686
[#687]: https://github.com/CodefyUI/CodefyUI/issues/687
[#688]: https://github.com/CodefyUI/CodefyUI/issues/688
[#689]: https://github.com/CodefyUI/CodefyUI/issues/689
[#690]: https://github.com/CodefyUI/CodefyUI/issues/690
[#691]: https://github.com/CodefyUI/CodefyUI/issues/691
[#692]: https://github.com/CodefyUI/CodefyUI/issues/692
[#693]: https://github.com/CodefyUI/CodefyUI/issues/693
[#694]: https://github.com/CodefyUI/CodefyUI/issues/694
[#695]: https://github.com/CodefyUI/CodefyUI/issues/695
[#696]: https://github.com/CodefyUI/CodefyUI/issues/696
[#697]: https://github.com/CodefyUI/CodefyUI/issues/697
[#698]: https://github.com/CodefyUI/CodefyUI/issues/698
[#699]: https://github.com/CodefyUI/CodefyUI/issues/699
[#700]: https://github.com/CodefyUI/CodefyUI/issues/700
[#701]: https://github.com/CodefyUI/CodefyUI/issues/701
[#702]: https://github.com/CodefyUI/CodefyUI/issues/702
[#703]: https://github.com/CodefyUI/CodefyUI/issues/703
[#704]: https://github.com/CodefyUI/CodefyUI/issues/704
[#705]: https://github.com/CodefyUI/CodefyUI/issues/705
[#706]: https://github.com/CodefyUI/CodefyUI/issues/706
[#707]: https://github.com/CodefyUI/CodefyUI/issues/707
[#708]: https://github.com/CodefyUI/CodefyUI/issues/708
[#709]: https://github.com/CodefyUI/CodefyUI/issues/709
[#710]: https://github.com/CodefyUI/CodefyUI/issues/710
[#711]: https://github.com/CodefyUI/CodefyUI/issues/711
[#712]: https://github.com/CodefyUI/CodefyUI/issues/712
[#713]: https://github.com/CodefyUI/CodefyUI/issues/713
[#714]: https://github.com/CodefyUI/CodefyUI/issues/714
[#730]: https://github.com/CodefyUI/CodefyUI/pull/730
[#731]: https://github.com/CodefyUI/CodefyUI/pull/731
[#732]: https://github.com/CodefyUI/CodefyUI/pull/732
[#733]: https://github.com/CodefyUI/CodefyUI/pull/733
[#734]: https://github.com/CodefyUI/CodefyUI/pull/734
[#735]: https://github.com/CodefyUI/CodefyUI/pull/735
[#736]: https://github.com/CodefyUI/CodefyUI/pull/736
[#737]: https://github.com/CodefyUI/CodefyUI/pull/737
[#739]: https://github.com/CodefyUI/CodefyUI/pull/739
[#740]: https://github.com/CodefyUI/CodefyUI/pull/740
[#741]: https://github.com/CodefyUI/CodefyUI/pull/741
[#742]: https://github.com/CodefyUI/CodefyUI/pull/742
[#743]: https://github.com/CodefyUI/CodefyUI/pull/743
[#744]: https://github.com/CodefyUI/CodefyUI/pull/744
[#745]: https://github.com/CodefyUI/CodefyUI/pull/745
[#625]: https://github.com/CodefyUI/CodefyUI/issues/625
[#620]: https://github.com/CodefyUI/CodefyUI/issues/620
[#618]: https://github.com/CodefyUI/CodefyUI/issues/618
[#623]: https://github.com/CodefyUI/CodefyUI/issues/623
[#624]: https://github.com/CodefyUI/CodefyUI/issues/624
[#619]: https://github.com/CodefyUI/CodefyUI/issues/619
[#621]: https://github.com/CodefyUI/CodefyUI/issues/621
[#622]: https://github.com/CodefyUI/CodefyUI/issues/622
[#635]: https://github.com/CodefyUI/CodefyUI/issues/635
[#636]: https://github.com/CodefyUI/CodefyUI/issues/636
[#637]: https://github.com/CodefyUI/CodefyUI/issues/637
[#638]: https://github.com/CodefyUI/CodefyUI/issues/638
[#639]: https://github.com/CodefyUI/CodefyUI/issues/639
[#522]: https://github.com/CodefyUI/CodefyUI/issues/522
[#640]: https://github.com/CodefyUI/CodefyUI/issues/640
[#641]: https://github.com/CodefyUI/CodefyUI/issues/641
[#654]: https://github.com/CodefyUI/CodefyUI/issues/654
[#502]: https://github.com/CodefyUI/CodefyUI/issues/502
[#426]: https://github.com/CodefyUI/CodefyUI/issues/426
[#430]: https://github.com/CodefyUI/CodefyUI/issues/430
[#642]: https://github.com/CodefyUI/CodefyUI/issues/642
[#652]: https://github.com/CodefyUI/CodefyUI/issues/652
[#747]: https://github.com/CodefyUI/CodefyUI/pull/747
[#748]: https://github.com/CodefyUI/CodefyUI/pull/748
[#749]: https://github.com/CodefyUI/CodefyUI/pull/749
[#750]: https://github.com/CodefyUI/CodefyUI/pull/750
[#751]: https://github.com/CodefyUI/CodefyUI/pull/751
[#752]: https://github.com/CodefyUI/CodefyUI/pull/752
[#753]: https://github.com/CodefyUI/CodefyUI/pull/753
[#757]: https://github.com/CodefyUI/CodefyUI/pull/757
[#760]: https://github.com/CodefyUI/CodefyUI/pull/760
[#762]: https://github.com/CodefyUI/CodefyUI/pull/762
[#765]: https://github.com/CodefyUI/CodefyUI/issues/765
[#766]: https://github.com/CodefyUI/CodefyUI/issues/766
[#767]: https://github.com/CodefyUI/CodefyUI/issues/767
[#768]: https://github.com/CodefyUI/CodefyUI/issues/768
[#769]: https://github.com/CodefyUI/CodefyUI/issues/769
[#770]: https://github.com/CodefyUI/CodefyUI/issues/770
[#771]: https://github.com/CodefyUI/CodefyUI/issues/771
[#772]: https://github.com/CodefyUI/CodefyUI/issues/772
[#802]: https://github.com/CodefyUI/CodefyUI/issues/802
[#809]: https://github.com/CodefyUI/CodefyUI/issues/809
[#808]: https://github.com/CodefyUI/CodefyUI/issues/808
[#829]: https://github.com/CodefyUI/CodefyUI/issues/829
[#839]: https://github.com/CodefyUI/CodefyUI/issues/839
[#774]: https://github.com/CodefyUI/CodefyUI/issues/774
[#775]: https://github.com/CodefyUI/CodefyUI/issues/775
[#783]: https://github.com/CodefyUI/CodefyUI/issues/783
[#793]: https://github.com/CodefyUI/CodefyUI/issues/793
[#776]: https://github.com/CodefyUI/CodefyUI/issues/776
[#773]: https://github.com/CodefyUI/CodefyUI/issues/773
[#777]: https://github.com/CodefyUI/CodefyUI/issues/777
[#780]: https://github.com/CodefyUI/CodefyUI/issues/780
[#782]: https://github.com/CodefyUI/CodefyUI/issues/782
[#786]: https://github.com/CodefyUI/CodefyUI/issues/786
[#781]: https://github.com/CodefyUI/CodefyUI/issues/781
[#784]: https://github.com/CodefyUI/CodefyUI/issues/784
[#785]: https://github.com/CodefyUI/CodefyUI/issues/785
[#791]: https://github.com/CodefyUI/CodefyUI/issues/791
[#789]: https://github.com/CodefyUI/CodefyUI/issues/789
[#790]: https://github.com/CodefyUI/CodefyUI/issues/790
[#845]: https://github.com/CodefyUI/CodefyUI/issues/845
[#778]: https://github.com/CodefyUI/CodefyUI/issues/778
[#764]: https://github.com/CodefyUI/CodefyUI/issues/764
[#788]: https://github.com/CodefyUI/CodefyUI/issues/788
[#794]: https://github.com/CodefyUI/CodefyUI/issues/794
[#838]: https://github.com/CodefyUI/CodefyUI/issues/838
[#842]: https://github.com/CodefyUI/CodefyUI/issues/842
[#856]: https://github.com/CodefyUI/CodefyUI/issues/856
[#863]: https://github.com/CodefyUI/CodefyUI/issues/863
[#841]: https://github.com/CodefyUI/CodefyUI/issues/841
[#840]: https://github.com/CodefyUI/CodefyUI/issues/840
[#792]: https://github.com/CodefyUI/CodefyUI/issues/792
