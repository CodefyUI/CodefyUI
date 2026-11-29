const en = {
  // Toolbar
  'toolbar.run': 'Run',
  'toolbar.running': 'Running...',
  // A run submitted but waiting to start (#680).
  'toolbar.queued': 'Queued...',
  'toolbar.stop': 'Stop',
  // The Run split button's menu (#775).
  'toolbar.runMenu.aria': 'More ways to run',
  'toolbar.queueOn': 'Queue on...',
  'toolbar.queueOn.title': 'Submit this graph as a queued run, on this server or a worker',
  // The Queue on... dialog (#775).
  'lazyChunk.failed': 'This part of the app could not be loaded. Try again; if it keeps failing, reload the page.',
  'queueRun.title': 'Queue run',
  'queueRun.close': 'Close',
  'queueRun.target': 'Target',
  'queueRun.target.local': 'This server',
  'queueRun.target.worker': '{name} ({status}): {devices}',
  'queueRun.target.any': 'Any available',
  'queueRun.target.oneShot': 'A one-shot worker (cdui agent start --one-shot)',
  'queueRun.workersError': 'Could not list workers: {error}',
  'queueRun.offlineHint': '{name} is offline: the run waits in the queue until it connects.',
  'queueRun.disabledHint': 'A disabled SSH worker takes no runs: enable it in the Workers panel first.',
  'queueRun.disconnectedHint': '{name} is disconnected: the run waits in the queue until it reconnects.',
  'queueRun.noWorkers': 'No worker is connected to this server yet; runs go to this server.',
  'queueRun.openWorkers': 'Add a worker',
  'queueRun.devices': 'Devices',
  'queueRun.noDevices': 'no devices',
  'queueRun.kind.cpu': 'CPU',
  'queueRun.kind.cuda': 'CUDA GPU',
  'queueRun.kind.mps': 'Apple MPS',
  'queueRun.anyHint': 'The run goes to the first connected worker with a free device of this kind, and to this server last.',
  'queueRun.localHint': 'A run on this server uses one device.',
  'queueRun.oneShotHint': 'The run waits for a one-shot worker with a device of this kind (a SLURM job or an ssh command running cdui agent start --one-shot). Each one-shot worker takes one run. If none takes it within the server\'s one-shot timeout (24 hours by default), the run fails.',
  'queueRun.serverPicks': 'the server picks its best device',
  'queueRun.tabDevice': "the tab's device, as set",
  // A card's name inside a run given a device set (#774).
  'queueRun.alias': '{device} -> {alias} in this run',
  'queueRun.name': 'Name',
  'queueRun.seed': 'Random seed',
  'queueRun.seedNone': 'none',
  'queueRun.deterministic': 'Deterministic algorithms',
  'queueRun.recordOutputs': 'Record node outputs',
  'queueRun.recordOutputsWorker': 'Recorded outputs stay on the worker. The Inspector reads them from it while it is connected.',
  'queueRun.recordOutputsOneShot': 'A one-shot worker exits when its run ends, so its outputs cannot be recorded.',
  // Node provenance (#344).
  'queueRun.provenance': 'Data and model provenance',
  'queueRun.provenance.off': 'Off',
  'queueRun.provenance.identity': 'Identity (path, size, modified time)',
  'queueRun.provenance.content': 'Content hash (sha256)',
  'queueRun.provenance.hint': 'Records which dataset files and model weights the run read, with revisions and row counts where the node knows them. A content hash reads each file once; later runs reuse the hashes of files whose size and modified time are unchanged.',
  'queueRun.error.seed': 'The seed must be a whole number, 0 or more.',
  // Memory admission on a shared card (#788).
  'queueRun.memory': 'Memory budget (GiB per device)',
  'queueRun.memory.hint': 'A device shared by memory takes the run while its budget, plus its CUDA context, fits; the worker caps the run to its budget, so a run that outgrows it runs out of memory alone.',
  'queueRun.memory.loading': 'Looking up earlier runs of this graph and estimating its memory...',
  'queueRun.memory.suggested': 'Suggested from the last run of this graph: its peak was {peak}, plus 20%.',
  'queueRun.memory.none': 'No earlier run of this graph reported its peak memory: declare a budget.',
  // The static estimate (#794): never presented as a measured peak.
  'queueRun.memory.tag.measured': 'Measured',
  'queueRun.memory.tag.estimate': 'Estimate',
  'queueRun.memory.tag.rough': 'Rough estimate',
  'queueRun.memory.estimated': 'Not a measured peak: no earlier run of this graph on these devices reported one. Estimated from the model: {parts}. Queued as it is, the run is capped to this estimate (marked est. in Runs); change it if you know better. The next run of this graph is measured.',
  'queueRun.memory.part.weights': '{params} parameters x 4 bytes (weights) = {weights}',
  'queueRun.memory.part.trainActivations': 'activations of a training step at batch {batch} about {activations}',
  'queueRun.memory.part.evalActivations': 'activations of an evaluation pass at batch {batch} about {activations}',
  'queueRun.memory.part.workspace': '{workspace} of library workspace',
  'queueRun.memory.part.reserve': '{reserve} of allocator reserve (20%)',
  'queueRun.memory.part.autocast': '{params} parameters x 2 bytes ({precision} copies for autocast) = {bytes}',
  'queueRun.memory.part.trainState': '{trainable} trainable parameters x {perParam} bytes (gradients, optimizer state) = {bytes}',
  'queueRun.memory.list.pair': '{rest} and {last}',
  'queueRun.memory.list.next': '{rest}, {item}',
  'queueRun.memory.list.last': '{rest}, and {last}',
  'queueRun.memory.rough': 'About {size}, too rough to offer: {why}. Declare a budget.',
  'queueRun.memory.rough.uncounted': 'could not count {nodes}',
  'queueRun.memory.rough.shapes': 'no input shape for the activations of {nodes}',
  'queueRun.memory.rough.batch': 'no batch size in the graph (assumed {batch})',
  'queueRun.memory.rough.guessed': 'the graph does not give the input size of {nodes}',
  'queueRun.memory.estimateFailed': 'Could not look up a suggestion: {error}',
  'queueRun.memory.wait': 'Wait in the queue when it does not fit now',
  'queueRun.memory.noTotal': '{devices} is shared by memory but reports no memory total (an MPS card reports none), so it cannot admit a run by budget and refuses this one. Set it to exclusive in Workers to run here.',
  'queueRun.memory.awaitingReport': '{devices} has not reported its memory yet (it comes with the worker\'s next heartbeat): the budget is judged against the card once it has.',
  'queueRun.error.memory': 'The memory budget must be a number above 0 and at most 4096.',
  'queueRun.error.noDevice': 'Choose at least one device.',
  'queueRun.submit': 'Queue',
  'queueRun.submitting': 'Queueing...',
  'queueRun.queued': 'Queued {name}',
  'queueRun.show': 'Show',
  'toolbar.device.aria': 'Device for this graph',
  // Says nothing about overriding Settings: the first option in this select
  // is "Follow Settings", and it is a choice the graph stores like any other.
  'toolbar.device.title': 'Which device this graph runs on; the choice is saved in the graph file',
  'toolbar.device.follow': 'Follow Settings ({device})',
  'toolbar.reloadNodes': 'Reload Nodes',
  'toolbar.reloadNodes.title': 'Reload node definitions from backend',
  'toolbar.reload.fail': 'Reload failed: {error}',

  // Menu: File
  'toolbar.menu.file': 'File',
  // File > Open... shows the Graphs panel, where saved graphs are listed (#689).
  'toolbar.open': 'Open...',
  'toolbar.open.title': 'Show the saved graphs in the Graphs panel',
  'toolbar.save': 'Save',
  'toolbar.save.prompt': 'Enter a name for this graph:',
  'toolbar.save.success': 'Graph "{name}" saved successfully.',
  'toolbar.save.fail': 'Save failed: {error}',
  'toolbar.save.overwriteConfirm': 'A graph named {name} already exists and will be overwritten - continue?',
  'toolbar.saveAs': 'Save As...',
  // Opening and importing a graph are the Graphs panel's now, and the menu
  // that used to own these two keys is gone. They stay under `toolbar.` --
  // and stay here -- because they are still the wording a failed read is
  // reported in wherever it happened. One raiser each today: the panel's row
  // open raises `load.fail`, and `utils/importGraphFile.ts` raises
  // `import.fail`. They are not interchangeable.
  'toolbar.load.fail': 'Load failed: {error}',
  'toolbar.import.fail': 'Import failed: {error}',
  'toolbar.clear': 'Clear Canvas',
  'toolbar.clear.confirm': 'Clear everything on the canvas? Ctrl+Z undoes it.',

  // Menu: Export
  'toolbar.menu.export': 'Export',
  'toolbar.export.empty': 'Canvas is empty. Add some nodes before exporting.',
  'toolbar.exportJson': 'Export as JSON',
  'toolbar.exportJson.title': 'JSON file, including subgraphs',
  'toolbar.exportJson.empty': 'Canvas is empty. Add some nodes before exporting.',
  'toolbar.export': 'Export as Subgraph',
  'toolbar.export.title': 'Save this graph as a reusable preset, listed in the Nodes tab',
  'toolbar.export.prompt': 'Enter a name for this subgraph:',
  'toolbar.export.success': 'Subgraph "{name}" is now in the Nodes tab.',
  'toolbar.export.fail': 'Export failed: {error}',
  // core#137: a preset carries only nodes + edges, so it cannot hold the
  // definition an instance node points at. Refusing names the blocks so the
  // user knows exactly which ones to expand first.
  'toolbar.export.subgraphRefused':
    'Expand the collapsed blocks ({names}) before exporting: a preset cannot carry their contents.',
  // #476: the name becomes a FILENAME on the server, and the server now
  // refuses the ones it cannot store with a code rather than prose --
  // `{detail: {code, ...}}`, no message. These are that prose, written where
  // the user's language is known. Each says what is wrong AND what to type
  // instead; the outer sentence is `toolbar.export.fail`, so none of them
  // repeats "Export failed".
  'toolbar.export.name.empty': 'The subgraph name cannot be blank. Type a name and try again.',
  'toolbar.export.name.separator':
    'The subgraph name cannot contain "{character}", which would make it a path. Use letters, numbers, spaces, - or _.',
  // The codepoint is the only visible trace of a character that is, by
  // definition, invisible: it is what a paste from a terminal or a
  // spreadsheet leaves behind.
  'toolbar.export.name.controlCharacter':
    'The subgraph name contains an invisible control character ({codepoint}). Delete it and type the name again.',
  'toolbar.export.name.dotSegment':
    'A name made only of dots is not a name. Use one with letters or numbers in it.',
  'toolbar.export.name.reservedDevice':
    '"{reserved}" is a name Windows keeps for a device, so no file can be called that. Pick another name.',
  'toolbar.export.name.escapesDir':
    'That name would write the file outside the presets folder. Use a plain name with no path in it.',
  'toolbar.export.name.fileExists':
    'A subgraph is already saved as {filename}. Pick another name.',
  // #520: `limit` counts the bytes of the file name the preset is stored
  // under, not the characters typed.
  'toolbar.export.name.reservedCharacter':
    'The subgraph name cannot contain "{character}", which Windows does not allow in file names. Use letters, numbers, spaces, - or _.',
  'toolbar.export.name.tooLong':
    'The subgraph name is too long to be stored as a file name (at most {limit} bytes). Shorten it.',
  // A rule added to the server after this editor shipped. The code is kept in
  // the sentence because it is the only part worth quoting in a bug report.
  'toolbar.export.name.unknownRule':
    'The server refused this name ({code}). Use a plain name: letters, numbers, spaces, - or _.',
  // #618/#623: `name.exists` is shown under the name box, which asks again.
  // The `graph.*` refusals end the export, inside `toolbar.export.fail`.
  'toolbar.export.name.exists':
    'A subgraph or preset called "{name}" already exists. Pick another name.',
  'toolbar.export.graph.empty':
    'The canvas has nothing to export besides Start, notes and bypassed nodes.',
  'toolbar.export.graph.noPorts':
    'The subgraph needs at least one unconnected input or output to become its port.',
  'toolbar.export.graph.unknownPreset':
    'The preset card "{preset}" is not installed here, so it cannot be copied in.',
  'toolbar.export.graph.unknownNode':
    'The node type "{type}" is not installed here, so it cannot be copied in.',
  'toolbar.exportPython': 'Export as Python',
  'toolbar.exportPython.title': 'Python script that runs this graph; needs the CodefyUI backend environment',
  'toolbar.exportPython.empty': 'Canvas has no executable nodes. Add a node before exporting.',
  'toolbar.exportPython.fail': 'Python export failed: {error}',
  // #557: a file param holding an absolute path ties the exported script to
  // this computer. `{nodes}` names up to three as `Block ▸ Node (path)`;
  // `.more` counts the rest.
  'toolbar.exportPython.absolutePath':
    'Absolute paths work only on this computer: {nodes}. Use just the file name instead.',
  'toolbar.exportPython.absolutePath.more': 'and {count} more',
  // #792: a TrainingLoop with strategy=ddp. The exported script trains it in
  // one process. `{nodes}` names up to three as `Block ▸ Node`.
  'toolbar.exportPython.ddpStrategy':
    'strategy=ddp trains across GPUs only in a run on a worker with two or more cards; the exported script trains {nodes} in one process.',
  // Asked before Export as JSON / Python downloads a tab that is not saved
  // yet; a saved graph exports under its own file's name. `{ext}`: py, json.
  'toolbar.exportName.prompt': 'File name for the .{ext} file',
  'toolbar.exportName.reserved': 'Windows reserves this name; pick another',
  'toolbar.exportDiagram.svg': 'Export Diagram (SVG)',
  'toolbar.exportDiagram.png': 'Export Diagram (PNG)',
  'toolbar.exportDiagram.title': 'Image of nodes, ports and connections; no parameter values',
  'toolbar.exportDiagram.empty': 'Canvas is empty. Add some nodes before exporting.',
  'toolbar.exportDiagram.fail': 'Diagram export failed: {error}',

  // Status
  'status.idle': 'Idle',
  'status.running': 'Running',
  // The toolbar status while a submitted run waits to start (#680).
  'status.queuedDevice': 'Queued (#{position} on {device})',
  'status.queuedDeviceNoPosition': 'Queued (on {device})',
  'status.queuedSeed': 'Queued (waiting for a run)',
  'status.completed': 'Completed',
  'status.error': 'Error',
  'status.skipped': 'Skipped',
  'status.cached': 'Cached',
  'status.interrupted': 'Interrupted',
  'status.bypassed': 'Bypassed',
  'status.unselected': 'Not selected',
  // Why a tab left Running without anyone pressing Stop (#552). Each one is a
  // toast and the same line in the Execution Log.
  'status.runInterrupted': 'The server stopped or restarted, so this run was interrupted.',
  'status.runNotStarted':
    'This run was not started because the server is busy with other runs. Try again when one finishes.',
  'status.runUnconfirmed':
    'The connection dropped before the server confirmed this run. The Runs panel shows whether it started.',

  // Connection (WebSocket reconnect surface)
  'connection.lost': 'Connection lost. Reconnecting…',
  'connection.restored': 'Connection restored',
  'connection.failed': 'Could not reconnect to the execution server',
  'connection.tooLarge':
    'Graph too large to send. The server refused the message and closed the '
    + 'connection. Simplify the graph, or raise the server’s WebSocket '
    + 'message limit (CODEFYUI_WS_MAX_MESSAGE_BYTES).',

  // Node Palette
  'palette.title': 'Nodes',
  'palette.search': 'Search nodes...',
  'palette.loading': 'Loading nodes...',
  'palette.loadFail': 'Failed to load nodes: {error}',
  'palette.retry': 'Retry',
  'palette.noMatch': 'No matching nodes',
  'palette.didYouMean': 'Did you mean',
  'palette.empty': 'No nodes available',
  'palette.hint': 'Drag nodes onto the canvas',
  'palette.namesOnly': 'Names only',
  'palette.namesOnly.title': 'Show node names only, without the description line',
  'palette.fromPlugin': 'From plugin: {plugin}',
  'palette.fromProjectMods': 'From this project’s mods/ folder',
  'palette.fromCustom': 'Custom node, installed on this computer',
  // Heading of the presets group inside the Nodes tab. It repeats the old tab
  // label on purpose: presets are now one category among the node categories,
  // and a category needs its own heading key to sit beside them.
  'palette.presets.category': 'Presets',
  // A preset row's badge, one per difficulty tag a preset can carry. A preset
  // with none of them shows no badge (#623).
  'palette.preset.difficulty.beginner': 'beginner',
  'palette.preset.difficulty.intermediate': 'intermediate',
  'palette.preset.difficulty.advanced': 'advanced',

  // Sidebar rail (#126)
  'sidebar.rail.aria': 'Sidebar sections',
  'sidebar.tab.nodes': 'Nodes',
  'sidebar.tab.graphs': 'Graphs',
  'sidebar.tab.templates': 'Templates',
  'sidebar.tab.custom': 'Custom & Plugins',
  'sidebar.tab.git': 'Source Control',
  'sidebar.collapse': 'Collapse sidebar',
  'sidebar.expand': 'Expand sidebar',
  'sidebar.resize': 'Resize sidebar',
  'sidebar.jumpTo': 'Jump to category',
  'sidebar.expandAll': 'Expand all',
  'sidebar.collapseAll': 'Collapse all',
  'sidebar.refresh': 'Refresh',

  // Sidebar: Graphs tab
  'graphs.search': 'Search saved graphs...',
  // Named rather than the generic `sidebar.refresh` the other tabs use: this
  // list is the only sidebar panel whose contents change behind your back,
  // because every Save from the toolbar adds to it.
  'graphs.refresh': 'Refresh the graph list',
  'graphs.loading': 'Loading graphs...',
  'graphs.empty': 'No saved graphs',
  'graphs.noMatch': 'No matching graphs',
  'graphs.listFail': 'Failed to load graphs: {error}',
  'graphs.import': 'Import...',
  'graphs.import.title': 'A graph (.json) or a workspace (.cduiworkspace)',
  // Only a graph that needs a tab of its own meets the limit: an empty tab in
  // front is filled instead.
  'graphs.import.tabLimit': '{max}-tab limit reached. Close a tab, then import again.',
  'graphs.saveAs': 'Save as...',
  'graphs.repairedOnLoad': 'Repaired {count} thing(s) to open this graph, such as a wire to a node whose file is gone. Nothing was written: save to keep the repaired graph.',
  'graphs.droppedOnSave': 'Saved without {count} wire(s) that pointed at a missing node or repeated another wire.',
  'graphs.cannotOpen': 'Cannot be opened. Hover for why.',
  'graphs.newerStorage': 'Saved by a newer CodefyUI in a layout this version cannot read. Update CodefyUI to open it.',
  // One way to open, so the verb needs no qualifier: a row click opens the
  // graph in a tab of its own and never touches the canvas in front of you.
  'graphs.open': 'Open',
  // The answer to a click that has nowhere to go: the graph is open, and it
  // is open in the tab you are already looking at. Said out loud because the
  // alternative is a button that does nothing at all -- the most common case
  // of all, since the row you just opened is the row you are looking at.
  'graphs.alreadyOpen': '"{name}" is already open in this tab.',
  'graphs.rename': 'Rename',
  'graphs.delete': 'Delete',
  'graphs.rowMenu': 'More actions',
  'graphs.current': 'Current',
  'graphs.modified': 'Modified {when}',
  'graphs.rename.prompt': 'Enter a new name for this graph:',
  'graphs.rename.success': 'Renamed to "{name}".',
  'graphs.rename.fail': 'Rename failed: {error}',
  // Says "on disk" because everything else in this panel only changes what
  // the canvas shows; this one reaches the saved file itself.
  'graphs.delete.confirm': 'Delete "{name}"? The file is removed from disk.',
  'graphs.delete.confirmAction': 'Delete',
  'graphs.delete.success': 'Deleted "{name}".',
  'graphs.delete.fail': 'Delete failed: {error}',

  // Sidebar: Templates tab (#126)
  'templates.search': 'Search examples...',
  'templates.loading': 'Loading examples...',
  'templates.loadFail': 'Failed to load examples: {error}',
  'templates.empty': 'No examples available',
  'templates.noMatch': 'No matching examples',

  // Template gallery modal (core#128)
  'gallery.open': 'Templates',
  // Two buttons open the gallery and neither can just say "Templates": the
  // sidebar tab already carries that word as its heading, and the
  // empty-canvas overlay is headed "Build your first deep learning model".
  // The noun rides along because on the overlay it is the only thing that
  // says what is being browsed.
  'gallery.browse': 'Browse all templates',
  'gallery.open.title': 'Browse every built-in and plugin example',
  'gallery.title': 'Template Gallery',
  'gallery.subtitle': 'Built-in and plugin examples',
  'gallery.search': 'Search templates...',
  'gallery.close': 'Close template gallery',
  'gallery.list': 'Template list',
  'gallery.detail': 'Template details',
  'gallery.detailEmpty': 'Select a template',
  'gallery.noDescription': 'No description.',
  'gallery.edgeCount': '{count} connections',
  'gallery.sourceBuiltin': 'Built-in example',
  'gallery.sourcePlugin': 'From plugin pack "{plugin}"',
  'gallery.openNewTab': 'Open in new tab',
  'gallery.insert': 'Insert into this canvas',
  'gallery.insertHint': 'Nodes are added below your graph; one undo removes them.',
  // Learning Paths: ordered lessons over the examples (gallery Learn view,
  // Welcome screen, and the lesson card in the sidebar Templates tab).
  'learn.open': 'Learn',
  'learn.open.title': 'Learning paths: lessons in order, built on the examples',
  'learn.welcome': 'Learn step by step',
  'learn.paths': 'Learning paths',
  'learn.lessonList': 'Lessons',
  'learn.progress': '{done} of {total}',
  'learn.progressLabel': '{done} of {total} lessons done',
  'learn.level.beginner': 'Beginner',
  'learn.level.intermediate': 'Intermediate',
  'learn.level.advanced': 'Advanced',
  'learn.loading': 'Loading learning paths...',
  'learn.loadFail': 'Could not load learning paths: {error}',
  'learn.empty': 'No learning paths are available.',
  'learn.selectLesson': 'Select a lesson',
  'learn.lessonOf': 'Lesson {n} of {total}',
  'learn.objectives': 'What you will learn',
  'learn.try': 'Try this',
  'learn.check': 'Check yourself',
  'learn.reveal': 'Show answer',
  'learn.hide': 'Hide answer',
  'learn.markDone': 'Mark as done',
  'learn.done': 'Done',
  'learn.next': 'Next lesson',
  'learn.pathDone': 'Path complete',
  'learn.openLesson': 'Open lesson in new tab',
  'learn.close': 'Hide the lesson card for this tab',
  'learn.requires.download': 'Downloads data on first run',
  'learn.requires.gpu': 'Much faster on a GPU',
  'learn.requires.plugin': 'Needs the {plugin} pack',
  'learn.storageOff': 'This browser is not saving progress. Your progress is kept only until the page reloads.',

  // Sidebar: Custom & Plugins tab (#126)
  'customTab.section.nodes': 'Custom Nodes',
  'customTab.section.plugins': 'Plugins',
  'customTab.manage': 'Manage...',
  'customTab.plugins.open': 'Plugin Center...',
  // No hint under the empty plugins section: the header button one line above
  // it IS the Plugin Center, so a sentence naming that destination is the
  // same fact twice. The packs hint stays because it carries another one --
  // what a pack is.
  'customTab.plugins.empty': 'No plugins installed',
  'customTab.loadFail': 'Failed to load: {error}',

  // Config Panel
  'config.title': 'Node Config',
  'config.selectNode': 'Select a node to configure',
  'config.parameters': 'Parameters',
  'config.noParams': 'No parameters',
  'config.advanced': 'Advanced',
  'config.ports': 'Ports',
  'config.inputs': 'Inputs',
  'config.outputs': 'Outputs',
  'config.optional': 'optional',
  'config.execution': 'Execution',
  'config.range': 'Range: {min} to {max}',
  // Inline tensor grid editor (ConfigPanel). `{mode}` is rendered as a <code>
  // span holding the `value_mode` parameter name: it is the one word here the
  // reader has to go and find in the panel, so it must not read as prose.
  'tensorGrid.needExplicit': 'Set {mode} to explicit to edit these values.',
  'tensorGrid.tooLarge':
    '{total} elements is too many to edit here (max {max}). Set {mode} to random, zeros, ones or arange.',
  'tensorGrid.fillZero': 'Fill 0',
  'tensorGrid.fillOne': 'Fill 1',
  'tensorGrid.random': 'Random',
  'tensorGrid.cells': '{count} cells',
  // `dim` stays the tensor API's own word in every locale: it labels the axis
  // selector that sits right under the raw `shape` / `dtype` / `min` / `max`
  // read-out, and it is the word the student types in PyTorch (dim=0).
  'tensorGrid.dim': 'dim {dim}',
  // A captured tensor shown in part, under the full `shape` read-out (#640).
  // `slice` is the index the server took, e.g. `0, 0:218`; min / max / mean on
  // the same line describe the values shown.
  'tensorGrid.preview': 'Preview: slice [{slice}] · shape [{shape}] · {shown} of {total} values',
  'tensorGrid.slice': 'Slice [{slice}] · shape [{shape}] · {shown} of {total} values',

  // Node
  'node.opt': 'opt',
  'node.running': 'Running...',
  // The running footer's captions (#525). The embedding counts come from the
  // server as numbers, so every caption follows the UI language.
  'node.running.epoch': 'Epoch {epoch}/{total}',
  'node.running.loss': 'Loss: {loss}',
  'node.running.embedding': 'Embedding {current}/{total}',
  'node.completed': 'Completed',
  'node.cached': 'Cached',
  'node.skipped': 'Skipped',
  'node.unselected': 'Not selected',
  'node.error': 'Error: {error}',
  'node.bypassed': 'BYPASS',
  'node.bypassed.title': 'Skipped: input passes straight through',
  'node.code.empty': '(no code yet)',
  'node.code.moreLines': '+{count} more lines',

  // App-level error boundary (#555): the recovery screen left when a render
  // throws. `{newGraph}`, `{import}` and `{panel}` are the labels of the
  // buttons they name (`welcome.newGraph`, `graphs.import`,
  // `sidebar.tab.graphs`), passed in so they cannot drift.
  'appError.title': 'The page stopped because of an error.',
  'appError.hint':
    'Download a backup of your autosaved tabs first. If Reload brings this page back, start with an empty workspace, choose {newGraph}, and open the backup with {import} in the {panel} panel.',
  'appError.details': 'Details',
  'appError.details.later': 'Later errors:',
  'appError.backup': 'Download backup',
  'appError.reload': 'Reload',
  'appError.reset': 'Start with an empty workspace',
  'appError.backup.empty': 'Nothing to back up.',
  'appError.backup.unreadable': '{count} tab(s) could not be read and were left out.',
  'appError.backup.readFailed': 'Could not read the autosaved workspace: {error}',
  'appError.backup.makeFailed': 'Could not make the backup: {error}',
  'appError.reset.confirm': 'No backup was downloaded. Start with an empty workspace anyway?',
  'appError.reset.noCopy':
    'A copy of the current tabs could not be kept, so nothing was changed. Download a backup, then try again.',
  'appError.reset.noCopyLossy':
    'A copy of the current tabs could not be kept, and the backup leaves some tabs out, so nothing was changed.',
  'appError.reset.notChanged':
    'The saved tabs did not change, so the page was not reloaded. Another browser tab may be editing this workspace.',
  'appError.reset.failed': 'Could not start an empty workspace: {error}',

  // Results Panel
  'results.title': 'Execution Log',
  'results.training': 'Training',
  'results.trainingConfig': 'Config',
  'results.trainingEmpty': 'No training data yet.',
  'results.clear': 'Clear',
  'results.empty': 'Run the pipeline to see output.',
  'results.logDropped': 'Dropped {count} earlier log lines to keep the page responsive.',

  // Preset
  'preset.badge': 'PRESET',
  'preset.configure': 'Configure',
  // The button's own label is a bare verb, and the PRESET badge and node count
  // that tell a sighted reader what it configures are separate elements.
  'preset.configure.aria': 'Configure preset',
  'preset.nodeCount': '{count} nodes inside',
  'preset.nodesInside': 'nodes inside',
  'preset.apply': 'Apply',
  'preset.cancel': 'Cancel',
  'preset.generalGroup': 'General',

  // Empty Canvas
  'empty.title': 'Build your first deep learning model',
  'empty.subtitle': 'Pick an example',
  'empty.loading': 'Loading examples...',
  'empty.loadError': 'Failed to load example',

  // Welcome screen — what the workspace shows when no tab is open at all.
  // Separate copy from `empty.*` above, which greets an open but empty
  // canvas: there the user already has somewhere to build, so the heading
  // can go straight to the work. Here they have nothing, so the screen says
  // what this is first and offers the two ways in.
  'welcome.tagline': 'Build deep learning models by dragging nodes onto a canvas.',
  'welcome.newGraph': 'New blank graph',
  'welcome.openSaved': 'Open a saved graph',
  'welcome.examples': 'Or start from an example',

  // #554: one browser tab edits the workspace at a time, and this covers every
  // other one. "Browser tab" in full each time: a bare "tab" is one of the
  // app's own canvases.
  'workspaceLock.readOnly.title': 'Read-only in this browser tab',
  'workspaceLock.readOnly.body':
    'Only one browser tab can edit this workspace at a time. Changes made here are not saved.',
  'workspaceLock.moved.title': 'Editing moved to another browser tab',
  'workspaceLock.moved.body': 'Changes made here are no longer saved.',
  'workspaceLock.saving': 'Saving your last changes…',
  'workspaceLock.waiting': 'Waiting for the other browser tab to save…',
  'workspaceLock.editHere': 'Edit here',
  'workspaceLock.editHere.hint': 'Reloads this page with the latest saved work.',

  // Gallery main tags (phase 3): the category an example is filed under. The
  // order is the server's (`GET /api/examples/tags`), practical first.
  'examples.mainTag.quickstart': 'Quick start',
  'examples.mainTag.training': 'Training',
  'examples.mainTag.llm': 'LLM & RAG',
  'examples.mainTag.data': 'Data',
  'examples.mainTag.evaluation': 'Evaluation',
  'examples.mainTag.research': 'Experiments',
  'examples.mainTag.deploy': 'Deploy',
  'examples.mainTag.architectures': 'Architectures',
  'examples.mainTag.concepts': 'Concepts',
  'examples.mainTag.papers': 'Papers',
  'examples.mainTag.courses': 'Courses',
  'examples.mainTag.plugin': 'Plugin packs',
  'examples.mainTag.other': 'Other',
  // Free tags. A tag with no entry here is shown as written.
  'examples.tag.ab-test': 'A/B test',
  'examples.tag.ablation': 'Ablation',
  'examples.tag.activation': 'Activation',
  'examples.tag.api': 'API',
  'examples.tag.attention': 'Attention',
  'examples.tag.audio': 'Audio',
  'examples.tag.augmentation': 'Augmentation',
  'examples.tag.autoencoder': 'Autoencoder',
  'examples.tag.baseline': 'Baseline',
  'examples.tag.char-lm': 'Char LM',
  'examples.tag.checkpoint': 'Checkpoint',
  'examples.tag.cifar10': 'CIFAR-10',
  'examples.tag.cnn': 'CNN',
  'examples.tag.compare': 'Compare',
  'examples.tag.confusion-matrix': 'Confusion matrix',
  'examples.tag.convolution': 'Convolution',
  'examples.tag.cross-validation': 'Cross-validation',
  'examples.tag.data-mix': 'Data mix',
  'examples.tag.dataflow': 'Data flow',
  'examples.tag.ddpm': 'DDPM',
  'examples.tag.decision-boundary': 'Decision boundary',
  'examples.tag.decision-tree': 'Decision tree',
  'examples.tag.decoder': 'Decoder',
  'examples.tag.depth': 'Depth',
  'examples.tag.diffusion': 'Diffusion',
  'examples.tag.digits': 'Digits',
  'examples.tag.dqn': 'DQN',
  'examples.tag.dropout': 'Dropout',
  'examples.tag.early-stopping': 'Early stopping',
  'examples.tag.embeddings': 'Embeddings',
  'examples.tag.encoder': 'Encoder',
  'examples.tag.export': 'Export',
  'examples.tag.fine-tuning': 'Fine-tuning',
  'examples.tag.generalization': 'Generalization',
  'examples.tag.generation': 'Generation',
  'examples.tag.gradients': 'Gradients',
  'examples.tag.grpo': 'GRPO',
  'examples.tag.gru': 'GRU',
  'examples.tag.huggingface': 'Hugging Face',
  'examples.tag.hyperparameters': 'Hyperparameters',
  'examples.tag.imitation': 'Imitation learning',
  'examples.tag.inference': 'Inference',
  'examples.tag.initialization': 'Initialization',
  'examples.tag.io': 'I/O',
  'examples.tag.iris': 'Iris',
  'examples.tag.kl': 'KL divergence',
  'examples.tag.knn': 'KNN',
  'examples.tag.leakage': 'Data leakage',
  'examples.tag.learning-rate': 'Learning rate',
  'examples.tag.linear-models': 'Linear models',
  'examples.tag.lr-schedule': 'LR schedule',
  'examples.tag.lstm': 'LSTM',
  'examples.tag.mlp': 'MLP',
  'examples.tag.mnist': 'MNIST',
  'examples.tag.moe': 'MoE',
  'examples.tag.multimodal': 'Multimodal',
  'examples.tag.nlp': 'NLP',
  'examples.tag.noise': 'Noise',
  'examples.tag.normalization': 'Normalization',
  'examples.tag.optimization': 'Optimization',
  'examples.tag.pca': 'PCA',
  'examples.tag.policy-gradient': 'Policy gradient',
  'examples.tag.ppo': 'PPO',
  'examples.tag.preprocessing': 'Preprocessing',
  'examples.tag.pretraining': 'Pretraining',
  'examples.tag.q-learning': 'Q-learning',
  'examples.tag.rag': 'RAG',
  'examples.tag.regression': 'Regression',
  'examples.tag.regularization': 'Regularization',
  'examples.tag.resnet': 'ResNet',
  'examples.tag.retrieval': 'Retrieval',
  'examples.tag.returns': 'Returns',
  'examples.tag.reward-model': 'Reward model',
  'examples.tag.rl': 'RL',
  'examples.tag.rlhf': 'RLHF',
  'examples.tag.rnn': 'RNN',
  'examples.tag.robotics': 'Robotics',
  'examples.tag.safetensors': 'safetensors',
  'examples.tag.sampling': 'Sampling',
  'examples.tag.seeds': 'Seeds',
  'examples.tag.segmentation': 'Segmentation',
  'examples.tag.sequence': 'Sequence',
  'examples.tag.sklearn': 'scikit-learn',
  'examples.tag.split': 'Data split',
  'examples.tag.statistics': 'Statistics',
  'examples.tag.supervised': 'Supervised',
  'examples.tag.svm': 'SVM',
  'examples.tag.sweep': 'Sweep',
  'examples.tag.tabular': 'Tabular',
  'examples.tag.tensors': 'Tensors',
  'examples.tag.timeseries': 'Time series',
  'examples.tag.trajectories': 'Trajectories',
  'examples.tag.transfer-learning': 'Transfer learning',
  'examples.tag.transformer': 'Transformer',
  'examples.tag.unet': 'U-Net',
  'examples.tag.vision': 'Vision',
  'examples.tag.vla': 'VLA',
  'examples.tag.vqa': 'VQA',
  'examples.tag.world-model': 'World model',
  'examples.tag.zh-tw': 'zh-TW',
  // Main-tag chips, the tag filter and the blank-graph card.
  'examples.filter.all': 'All',
  'examples.filter.mainTags': 'Example categories',
  'examples.filter.tags': 'Filter by tag',
  'examples.filter.tagsCount': 'Filter by tag ({count})',
  'examples.filter.more': 'More tags',
  'examples.filter.fewer': 'Fewer tags',
  'examples.filter.tagCount': '{tag}, {count} examples',
  'examples.filter.clear': 'Clear filters',
  'examples.filter.emptyTitle': 'No examples match these filters',
  'examples.filter.emptyMainTag': 'Category: {name}',
  'examples.filter.emptyTags': 'Tags: {tags}',
  'examples.filter.emptyQuery': 'Search: "{query}"',
  'examples.card.moreTags': '+{count}',
  'examples.card.moreTagsTitle': '{count} more tags: {tags}',
  'examples.blank.name': 'Blank graph',
  'examples.blank.desc': 'Start from an empty canvas',
  'gallery.tags': 'Tags',
  'gallery.tagApply': 'Show examples tagged {tag}',
  'gallery.mainTagApply': 'Show the {name} category',
  // An example's category is its folder under examples/; these label it.
  'examples.category.Classical': 'Classical',
  'examples.category.Model_Architecture': 'Model Architecture',
  'examples.category.Others': 'Others',
  'examples.category.Papers': 'Papers',
  'examples.category.Usage_Example': 'Usage Example',

  // Context Menu
  'contextMenu.rename': 'Rename',
  'contextMenu.duplicate': 'Duplicate',
  'contextMenu.delete': 'Delete',
  'contextMenu.rename.prompt': 'Enter a new name for this node:',
  'contextMenu.addTextNote': 'Add Text Note',
  'contextMenu.addImageNote': 'Add Image Note',
  'contextMenu.bypass': 'Bypass',
  'contextMenu.unbypass': 'Remove Bypass',
  'contextMenu.collapseToSubgraph': 'Collapse to subgraph',
  'contextMenu.enterSubgraph': 'Enter subgraph',
  'contextMenu.expandSubgraph': 'Expand subgraph here',

  // Subgraphs (core#137)
  'subgraph.badge': 'Subgraph',
  'subgraph.nodeCount': '{count} nodes',
  'subgraph.missing': 'definition missing',
  // Last-resort name for a block with neither a name nor an id -- an
  // instance whose type is a bare `subgraph:`, which only a hand-edited or
  // plugin-produced file can produce. Naming it "()" would be worse.
  'subgraph.unnamed': 'an unnamed block',
  'subgraph.breadcrumb.root': 'Main',
  'subgraph.breadcrumb.back': 'Back',
  'subgraph.breadcrumb.jump': 'Go back to this level',
  'subgraph.breadcrumb.exitAll': 'Back to the main graph',
  'subgraph.rename.hint': 'Click to rename this subgraph',
  'subgraph.rename.label': 'Subgraph name',
  'subgraph.collapse.too-few':
    'Select at least two nodes to collapse them into a subgraph',
  'subgraph.collapse.contains-start':
    'A Start node cannot go inside a subgraph - it marks where the whole graph begins',
  'subgraph.collapse.contains-note':
    'Notes are annotations, not part of a subgraph - deselect them first',
  'subgraph.collapse.read-only': 'This graph is open read-only',
  'subgraph.collapse.shared-input':
    'An input of a selected node has more than one wire, at least one from outside the selection. An input takes one source: delete the extra wires, or route them through a Switch, then collapse again.',
  'subgraph.collapse.namePrompt': 'Name this subgraph',
  'subgraph.collapse.notConvex':
    'These nodes sit between the ones you selected, so the block would feed back into itself: {nodes}. Add them to the selection.',
  // Overflow tail for the list above. Error toasts never auto-dismiss and the
  // list is not scrollable, so a graph with fifty blockers (or one node with
  // a very long label) would otherwise paint a wall of text over the canvas
  // with no way to get rid of it. The blockers are all added to the selection
  // anyway, so the message only has to name enough of them to be recognisable.
  'subgraph.collapse.andMore': 'and {count} more',
  'subgraph.detail.interface': 'Interface',
  'subgraph.detail.inputs': 'Inputs',
  'subgraph.detail.outputs': 'Outputs',
  'subgraph.detail.enter': 'Enter subgraph',
  'subgraph.detail.empty': 'No ports exposed',
  // An empty level inside a block, in place of the example gallery an empty
  // tab shows: a starter cannot open there, so the canvas says what it is and
  // the way back out (#622).
  'subgraph.emptyLevel.title': 'This subgraph is empty',
  'subgraph.emptyLevel.hint': 'Back, above, returns to the graph around it.',

  // Notes
  'note.placeholder': 'Click to edit...',
  'note.imagePlaceholder': 'Click to upload image',
  'note.bind': 'Bind to Nearest Node',
  'note.unbind': 'Unbind Note',
  'note.changeColor': 'Change Color',
  'note.layoutWarning': 'Unbound notes were not repositioned by auto-layout.',
  'note.boundToNode': 'Bound to node',

  // Tabs
  'tabs.add': 'New tab',
  'tabs.defaultName': 'Tab {n}',
  'tabs.closeRunning': 'This tab is still running. Close it anyway?',
  'tabs.close.confirmTitle': 'Close "{name}"?',
  'tabs.close.confirmMessage':
    'Closing discards this tab and its {count} nodes. This cannot be undone. Save first if you need them.',
  'tabs.close.confirmButton': 'Close tab',

  // Tab bar chrome (#341)
  'tabBar.readOnly': 'Read-only',
  'tabBar.sourceTitle': 'Opened by {plugin}',
  // What a screen reader hears for the strip and its tabs (#402). A tab's name
  // is set rather than read off the tab, so it repeats what the badge and the
  // tooltip above show.
  'tabBar.aria': 'Workspace tabs',
  'tabBar.source.aria': '{name}, opened by {plugin}',
  'tabBar.readOnly.aria': '{name}, read-only',
  'tabBar.running.aria': '{name}, running',
  'tabBar.close.aria': 'Close {name}',

  // Subgraph Editor (SequentialModel)
  'layersEditor.title': 'Model Architecture',
  'layersEditor.palette': 'Layers',
  'layersEditor.apply': 'Apply',
  'layersEditor.cancel': 'Cancel',
  'layersEditor.import': 'Import',
  'layersEditor.export': 'Export',
  'layersEditor.import.title': 'Import an architecture file',
  'layersEditor.export.title': 'Export as JSON',
  'layersEditor.empty': 'Drag a layer here to start',
  'layersEditor.layerCount': '{count} layers',
  'layersEditor.params': 'Parameters',
  'layersEditor.noParams': 'No parameters',
  'layersEditor.deleteLayer': 'Delete',
  'layersEditor.param.causalHint': 'Each position attends only to itself and earlier positions. Turn on for a next-token language model.',
  'layersEditor.param.learnedHint': 'Use a trainable position table instead of the fixed sinusoidal one.',
  'layersEditor.hint': 'Double-click to edit architecture',
  'layersEditor.import.fail': 'Import failed: {error}',
  'layersEditor.import.selectModel': 'Select SequentialModel to Import',
  'layersEditor.import.noContent': 'No layers or SequentialModel nodes in this file.',
  'layersEditor.import.warnings': 'Imported with changes: {warnings}',
  'layersEditor.import.issue.reshapeNoBatch':
    'Reshape "{node}": shape "{shape}" needs a batch entry first (e.g. -1,784). The layer editor keeps the batch dim and takes the dims after it.',
  'layersEditor.import.issue.reshapeBatchDropped':
    'Reshape "{node}": the first entry of "{shape}" ({batch}) was read as the batch size and dropped; the layer keeps the incoming batch size.',
  'layersEditor.import.issue.addAlpha':
    'Add "{node}" computes a + {alpha} * b, and the layer editor\'s Add has no alpha. Set alpha to 1 on the canvas, or scale that branch first.',
  'layersEditor.import.issue.layerNormShape':
    'LayerNorm "{node}": normalized_shape "{shape}" is not a comma-separated list of integers. Fix it on the canvas, then import again.',
  'layersEditor.import.issue.attentionBatchFirst':
    'MultiHeadAttention "{node}" read (seq, batch, embed) on the canvas. The layer editor\'s attention is batch-first (batch, seq, embed); check the layers that feed it.',
  'layersEditor.import.issue.crossAttention':
    'MultiHeadAttention "{node}": query, key and value come from different nodes. The layer editor\'s attention is self-attention with one input; wire all three from one node, or build this part by hand.',
  'layersEditor.import.issue.meanSkipped':
    'Mean "{node}" was not imported: on the canvas it averages one tensor over a dim, and the layer editor\'s Mean averages two or more branches.',
  'layersEditor.searchLayers': 'Search layers...',
  'layersEditor.snapOn': 'Snap ON',
  'layersEditor.snapOff': 'Snap OFF',
  'layersEditor.snapTitle': 'Toggle grid snap',
  'layersEditor.autoLayout': 'Auto Layout',
  'layersEditor.autoLayoutTitle': 'Arrange top-to-bottom by connections',
  'layersEditor.category.io': 'I/O',
  'layersEditor.category.merge': 'Merge',
  'layersEditor.validation.cycle': 'Graph contains a cycle',
  'layersEditor.validation.noInput': 'Graph must have exactly one Input node',
  'layersEditor.validation.noOutput': 'Graph must have exactly one Output node',
  'layersEditor.validation.inputNeedsPort': 'Input node must have at least one port',
  'layersEditor.validation.outputNeedsPort': 'Output node must have at least one port',
  'layersEditor.validation.dupInputPorts': 'Input port names must be unique',
  'layersEditor.validation.dupOutputPorts': 'Output port names must be unique',
  'layersEditor.validation.outputEdgeCount':
    "Output port '{port}' must have exactly 1 incoming edge (got {count})",
  'layersEditor.validation.inputPortUnused': "Input port '{port}' is unused",
  'layersEditor.validation.layerEdgeCount':
    "Layer '{layer}' must have exactly 1 incoming edge (got {count})",
  'layersEditor.validation.unreachable': "Node '{layer}' is not reachable from Input",
  'layersEditor.validation.cannotReachOutput': "Node '{layer}' cannot reach Output",
  'layersEditor.import.emptyGraph': 'Empty or invalid graph',
  'layersEditor.category.convolution': 'Convolution',
  'layersEditor.category.normalization': 'Normalization',
  'layersEditor.category.pooling': 'Pooling',
  'layersEditor.category.regularization': 'Regularization',
  'layersEditor.category.linear': 'Linear',
  'layersEditor.category.recurrent': 'Recurrent',
  'layersEditor.category.attention': 'Attention',
  'layersEditor.category.utility': 'Utility',
  'layersEditor.category.activation': 'Activation',
  'layersEditor.port.add': 'Add port',
  'layersEditor.port.remove': 'Remove',
  'layersEditor.port.namePlaceholder': 'port name',
  'layersEditor.port.duplicate': 'Duplicate port name',
  'layersEditor.port.list': 'Ports',
  'layersEditor.layerNode.moreParams': '+{count} more',
  'layersEditor.hint.dilation': 'Spacing between kernel taps. 1 is a plain convolution.',
  'layersEditor.hint.groups': 'Set equal to in_channels (and out_channels) for a depthwise convolution.',
  'layersEditor.hint.bias': 'Turn off when a BatchNorm follows; it has its own shift.',
  'layersEditor.hint.negativeSlope': 'A negative input comes out multiplied by this.',
  'layersEditor.hint.softmaxDim': 'The dimension that sums to 1. -1 is the last one.',
  'layersEditor.hint.dropout2d': 'Zeroes whole channels of an (N, C, H, W) tensor during training.',

  // Tooltips
  'toolbar.tooltips.on': 'Tips ON',
  'toolbar.tooltips.off': 'Tips OFF',
  'toolbar.tooltips.title': 'Toggle node description tooltips',

  // Custom Node Manager
  'customNodes.title': 'Custom Node Manager',
  'customNodes.loading': 'Loading...',
  // Two empty states, two actions. The sidebar section's action is the
  // Manage... button one line above it, which opens this manager; the
  // manager's is the Upload .py button in its own footer, and only its empty
  // state can name that, so only its empty state does.
  'customNodes.empty': 'No custom nodes yet',
  'customNodes.emptyUpload': 'No custom nodes yet. Upload a .py file to add one.',
  'customNodes.enabled': 'Enabled',
  'customNodes.disabled': 'Disabled',
  'customNodes.delete': 'Delete',
  'customNodes.delete.confirm': 'Delete "{name}"? This cannot be undone.',
  'customNodes.upload': 'Upload .py',
  'customNodes.close': 'Close custom node manager',
  'toolbar.customNodes': 'Custom Nodes',

  // ParamField (file picker for model / image params)
  'paramField.upload.model': 'Upload model file',
  'paramField.upload.image': 'Upload image file',
  'paramField.upload.data': 'Upload data file (CSV)',
  'paramField.download': 'Download selected file',
  'paramField.refresh': 'Refresh file list',
  'paramField.selectFile': '-- select file --',
  // #557: a stored value the upload list does not hold (an absolute path, a
  // file read from the working folder). A prefix, because the select is
  // narrow and clips the end of a long path.
  'paramField.notInUploads': 'Not in uploads: {file}',
  'paramField.uploadFailed': 'Upload failed',
  'paramField.downloadFailed': 'Download failed',
  'paramField.secretHint': 'Session only, cleared on save. Store secrets in an environment variable.',
  // A node's device select (#839): a stored device this server does not
  // list, and the workers' cards by the name a run on that worker uses.
  'paramField.device.stored': '{device} (not on this server)',
  'paramField.device.notLocal': 'This server has no {device}: a run here falls back to another device and notes it in the run log.',
  'paramField.device.inRunGroup': "Inside a run's device set",
  'paramField.device.inRunHint': 'A worker run sees the cards of its device set as cuda:0, cuda:1, ... in set order; a node names them that way.',

  // ParamField (in-canvas Python, core#131)
  'paramField.code.checking': 'checking...',
  'paramField.code.ok': 'policy OK',
  'paramField.code.rejected': 'rejected',
  'paramField.code.unavailable': 'check unavailable',
  'paramField.code.atLine': 'Line {line}:',
  'paramField.code.noRun': 'No run(inputs, params) defined yet - this node will fail when the graph runs.',
  'paramField.code.allowed': 'Imports allowed: {modules}',

  // Grid Snap
  'toolbar.gridSnap.on': 'Snap ON',
  'toolbar.gridSnap.off': 'Snap OFF',
  'toolbar.gridSnap.title': 'Toggle grid snapping for node alignment',

  // Auto Layout
  'toolbar.autoLayout': 'Auto Layout',
  'toolbar.autoLayout.experiments': 'Layout Experiments',
  'toolbar.autoLayout.all': 'Layout All',
  'toolbar.autoLayout.selected': 'Layout Selected ({count})',

  // Execution errors
  'execution.error.noEntryPoints': 'No entry points defined. Drag a Start node from the palette and connect it to the node you want to start execution from.',

  // graphValidation.* -- Run's validation toasts, one key per code the
  // server's check sends (utils/validationToasts.ts). {node}, {source},
  // {target} and {cause} are node titles; the other slots are names and
  // values from the graph.
  'graphValidation.show': 'Show',
  'graphValidation.more': '{count} more not shown. Fix these and run again.',
  'graphValidation.missing_input': '{node}: input "{port}" is not connected',
  'graphValidation.missing_input.bypassed': '{node}: input "{port}" gets no data because "{cause}" is bypassed',
  'graphValidation.param_not_number': '{node}: "{param}" must be a number (got {value})',
  'graphValidation.param_below_min': '{node}: "{param}" is {value}, below the minimum {min}',
  'graphValidation.param_above_max': '{node}: "{param}" is {value}, above the maximum {max}',
  'graphValidation.param_not_an_option': '{node}: "{param}" is {value}, which is not one of its options ({options})',
  'graphValidation.unknown_node_type': '{node}: node type "{type}" is not installed',
  'graphValidation.unknown_node_type.modsNotLoaded': '{node}: "{type}" comes from this project’s mods/, which are not loaded. Review mods/ from the project menu to load them.',
  'graphValidation.unknown_preset': '{node}: preset "{preset}" is not available',
  'graphValidation.invalid_output_port': '{node} has no output "{port}"',
  'graphValidation.invalid_input_port': '{node} has no input "{port}"',
  'graphValidation.type_mismatch': '{source} output "{source_port}" ({source_type}) cannot feed {node} input "{port}" ({target_type})',
  'graphValidation.cycle': 'The graph has a loop: {path}',
  'graphValidation.preset_input_not_exposed': '{node} has no input "{port}": preset "{preset}" does not expose it',
  'graphValidation.preset_output_not_exposed': '{node} has no output "{port}": preset "{preset}" does not expose it',
  'graphValidation.preset_triggered_empty': '{node} is triggered, but preset "{preset}" has no nodes',
  'graphValidation.preset_triggered_all_fed': '{node} is triggered, but every node in preset "{preset}" is fed by another, so none can start',
  'graphValidation.subgraph_triggered_empty': '{node} is triggered, but the block has no nodes',
  'graphValidation.trigger_source_missing': 'A trigger into {node} comes from node "{source}", which is not in the graph. Remove that connection from the graph file.',
  'graphValidation.trigger_target_missing': 'A trigger from {node} goes to node "{target}", which is not in the graph. Remove that connection from the graph file.',
  'graphValidation.switch_selector_out_of_range': '{node}: selector is {value}, but this Switch has inputs 0 to {max}',
  'graphValidation.switch_selected_unwired': '{node}: selector is {value}, but "{port}" is not connected',
  'graphValidation.switch_input_types_differ': '{node}: its inputs carry different types ({types}). A Switch forwards one type, whichever input it selects.',
  'graphValidation.multiple_sources': '{node}: input "{port}" has {count} wires. An input takes one: keep one wire, or choose between them with a Switch.',
  'graphValidation.insertSwitch': 'Insert Switch',
  'graphValidation.insertSwitches': 'Insert Switches',
  'graphValidation.fanInOnLoad': 'This graph has {count} input(s) fed by more than one wire. An input now takes one, so Run refuses the graph until each has one wire or a Switch. Insert Switches keeps the value each input got before.',

  // Beginner-facing rewrites of raw Python/PyTorch exceptions (see
  // utils/errorMessages.ts). Each one names what to change, not just what broke.
  'error.missingTensorInput': "Connect a 'tensor' input to this node.",
  'error.missingInput': "Connect the required input '{key}'.",
  'error.linearShapeMismatch': 'Size mismatch: this layer received {got} features but is configured for {expected}. Set the layer\'s in_features to {got}, or change the previous layer so it outputs {expected}.',
  'error.invalidReshape': 'Cannot reshape to {shape}: the tensor has {size} elements, which does not divide evenly into that shape. Check the batch size and the dimensions of the previous layer.',
  'error.channelMismatch': 'Channel mismatch: this layer is configured for {expected} input channels but received {got}. Set its in_channels to {got}, or change what feeds it.',
  // Plain-language hints under a failed node's raw error (core/error_hints.py
  // sends the id and the numbers; the wording lives here).
  'errorHint.meaningLabel': 'What this means',
  'errorHint.tryLabel': 'What to try',
  'errorHint.linear_in_features.meaning': 'This Linear layer expects each example to arrive as {expected} numbers (its in_features), but the layer before it sent {got} numbers per example.',
  'errorHint.linear_in_features.try': 'Set this layer\'s in_features to {got}. Or change the layer before it so it outputs {expected} numbers.',
  'errorHint.linear_needs_flatten.meaning': 'This Linear layer received a tensor of shape {shape}. A Linear layer reads only the last dimension, so it got {got} numbers at each position instead of the {expected} its in_features asks for.',
  'errorHint.linear_needs_flatten.try': 'If each example should become one flat list of numbers (an image going into a classifier, for example), put a Flatten node before this layer and set in_features to every size after the first multiplied together. If the last dimension already holds the features (a sequence of tokens, for example), keep the shape and set in_features to that last size.',
  'errorHint.matmul_shape.meaning': 'Two tables of numbers (matrices) could not be multiplied: {a} and {b}. For a matrix multiply, the second size of the first one ({got}) must equal the first size of the second one ({expected}).',
  'errorHint.matmul_shape.try': 'Look at the shapes going into this node in the Inspector. Usually a layer before it outputs the wrong number of features, or one input needs to be transposed.',
  'errorHint.conv_channels.meaning': 'This convolution layer expects images with {expected} channels (its in_channels), but it received {got}. A channel is one color plane: a color image has 3, a grayscale image has 1.',
  'errorHint.conv_channels.try': 'Set this layer\'s in_channels to {got}. Or, if another convolution feeds it, set that layer\'s out_channels to {expected}.',
  'errorHint.norm_features.meaning': 'This normalization layer was built for {expected} channels, but its input has {got}.',
  'errorHint.norm_features.try': 'Set its num_features to {got}, so it matches the out_channels (or out_features) of the layer before it.',
  'errorHint.wrong_ndim.meaning': '{op} expects a tensor with {expected} dimensions, but it got one of shape {shape}, which has {got_ndim}. For images the dimensions are (channels, height, width), with an optional batch size in front.',
  'errorHint.wrong_ndim.try': 'If the data has no batch dimension yet, add one (for example with Unsqueeze at position 0). If it has too many, look for a Reshape or Flatten that is missing or in the wrong place.',
  'errorHint.size_mismatch.meaning': 'Two tensors were combined number by number, but at dimension {dim} one has size {a} and the other has size {b}. For that to work the sizes must be equal, or one of them must be 1.',
  'errorHint.size_mismatch.try': 'Check the shapes of both inputs in the Inspector, then change the layer that feeds one of them so the sizes at dimension {dim} match.',
  'errorHint.concat_size_mismatch.meaning': 'Tensors can only be joined if all their other sizes match. Here one has size {expected} and another has size {got}, at a dimension other than the one being joined ({dim}).',
  'errorHint.concat_size_mismatch.try': 'Check the shape of every input to this node, and change the layers that feed it so their sizes match everywhere except dimension {dim}.',
  'errorHint.batch_size_mismatch.meaning': 'The model made predictions for {input} examples, but there are labels for {target} examples. Each prediction needs exactly one label.',
  'errorHint.batch_size_mismatch.try': 'Make sure the predictions and the labels come from the same batch. If a Reshape or Flatten sits before the loss, check that it keeps the batch size as the first dimension.',
  'errorHint.reshape_invalid.meaning': 'The tensor holds {size} numbers in total, and the shape {shape} needs a different total, so the numbers cannot be rearranged into it.',
  'errorHint.reshape_invalid.try': 'Pick a shape whose sizes multiply to {size}. Writing -1 for one size lets PyTorch work it out, for example (batch, -1).',
  'errorHint.labels_not_long.meaning': 'This step needed whole numbers ({expected}) but received decimal numbers ({found}). In a classification loss this means the labels are decimals while the loss reads each label as a class number.',
  'errorHint.labels_not_long.try': 'If this node is a loss and the labels come from a TensorDataset or CSVReader node, set its target_type to "class". Otherwise convert the tensor that should hold whole numbers to long (also called int64), for example with a Cast node.',
  'errorHint.labels_extra_dim.meaning': 'The labels have one more dimension than this loss expects. For classification it wants one class number per example: shape (batch), not (batch, 1).',
  'errorHint.labels_extra_dim.try': 'If the labels come from a TensorDataset or CSVReader node, set its target_type to "class", which gives one whole-number class per example. Otherwise remove the extra dimension, for example with a Squeeze node.',
  'errorHint.dtype_mismatch.meaning': 'Two tensors in this step store their numbers in different types ({a} and {b}). PyTorch will not mix them by itself.',
  'errorHint.dtype_mismatch.try': 'Convert the input to the type the layer uses, usually float32. Data such as pixel values or CSV columns often arrives as whole numbers and needs converting first.',
  'errorHint.embedding_index_dtype.meaning': 'An Embedding layer looks up one row for each token number, so its input must be whole numbers. It received {found} instead.',
  'errorHint.embedding_index_dtype.try': 'Feed it token ids as whole numbers (long, also called int64), for example from a tokenizer, not decimal numbers.',
  'errorHint.target_out_of_range.meaning': 'One label is {target}, outside the range this loss accepts: with {classes} outputs per example, the labels must be whole numbers from 0 to {max}.',
  'errorHint.target_out_of_range.meaningShort': 'One label is {target}, outside the range of class numbers this loss accepts. Class numbers are whole numbers from 0 to one less than the number of outputs: a model with 10 outputs accepts 0 to 9, and never a negative label.',
  'errorHint.target_out_of_range.try': 'If a label is negative, or the labels start at 1 or skip numbers, renumber them as 0, 1, 2 and so on. If the labels are right, set out_features of the last layer to the number of classes (the largest label plus 1).',
  'errorHint.embedding_out_of_range.meaning': 'A token number is outside this Embedding layer\'s vocabulary: it has {vocab} entries, so the valid token numbers are 0 to {max}.',
  'errorHint.embedding_out_of_range.meaningShort': 'A token number is negative, or not smaller than this Embedding layer\'s vocabulary size (its num_embeddings).',
  'errorHint.embedding_out_of_range.try': 'First check that no token number is negative (padding written as -1, for example). If they are all 0 or more, set num_embeddings to at least the largest token number plus 1, which is usually the tokenizer\'s vocabulary size.',
  'errorHint.device_mismatch.meaning': 'Part of this step is on {a} and part is on {b}. Tensors must be on the same device (the CPU, or the same graphics card) to be used together.',
  'errorHint.device_mismatch.try': 'Run everything on one device. Check the run\'s device setting and any node with a device parameter, so the model and the data end up in the same place.',
  'errorHint.out_of_memory.meaning': 'The computer ran out of memory during this step. The model or the batch of data is too large for the memory that is free.',
  'errorHint.out_of_memory.try': 'Lower batch_size on the DataLoader node first. Making the model or the images smaller also helps. The error text above lists more options.',
  'errorHint.loss_not_finite.meaning': 'A number in training became NaN ("not a number") or infinite: the loss itself, or, when the error names a backward function such as SqrtBackward0, a gradient computed from it. A loss that grows until it overflows usually means each step changes the weights too much. A NaN gradient under a finite loss comes from an operation with no derivative at its input, such as the square root or logarithm of 0.',
  'errorHint.loss_not_finite.try': 'If the loss grew before it broke, lower the learning rate, for example to a tenth of what it is now. If the error names a backward function, look for a square root, logarithm or division that can receive 0. Also check the data for missing values, and that inputs are scaled to small ranges such as 0 to 1.',
  'errorHint.input_not_connected.meaning': 'This node needs something on its "{port}" input, but nothing arrived there: no wire is connected, or the node feeding it produced nothing.',
  'errorHint.input_not_connected.try': 'Drag a wire from an earlier node\'s output to the "{port}" port of this node, then run again.',
  'errorHint.file_not_found.meaning': 'The file or folder {path} does not exist where this node looked for it.',
  'errorHint.file_not_found.try': 'Check the path in the node\'s settings for typos, and that the file is on the computer the server runs on.',
  'errorHint.missing_package.meaning': 'This node uses the Python package "{package}", which is not installed on the server.',
  'errorHint.missing_package.try': 'Install it into the server\'s Python environment, then restart the server. The name to install can differ from the one in the error (sklearn, for example, is installed as scikit-learn).',
  'errorHint.missing_pack.meaning': 'This node needs the optional "{pack}" pack, which is not installed yet.',
  'errorHint.missing_pack.try': 'Open the Package Center, install the pack, and run again.',
  'errorHint.script_policy.meaning': 'The script tried to use something the safe script mode does not allow, such as files, the network or importing other modules.',
  'errorHint.script_policy.try': 'Rewrite that part using only the allowed modules (math, numpy, torch and a few others). The error text above names the line.',

  // Re-attach (#121): the run kept going while the tab was closed.
  'execution.reattached': 'Reconnected to a run that is still in progress',

  // Refused submit (#123). NOT a failure: nothing started, and the run this
  // tab is already following keeps going.
  'execution.rejected': 'This run was not started because the server is already running this tab\'s previous run. Wait for it to finish or press Stop.',
  'execution.refusal.runLimitReached': 'This run was not started. {running} runs are already going, and this server runs at most {limit} at once. Wait for one to finish, or stop one, then run again. (Whoever runs the server can raise the limit with CODEFYUI_RUN_INTERACTIVE_MAX_CONCURRENT.)',
  'execution.refusal.sessionBusy': 'This run was not started. This tab already has a run going. Wait for it to finish, or press Stop, then run again.',
  'execution.refusal.projectSwitching': 'This run was not started. CodefyUI is switching to another project. Run again in a moment.',
  'execution.refusal.serverShuttingDown': 'This run was not started. The server is shutting down. Start the server again, then run.',
  'execution.refusal.graphEmpty': 'The canvas has no nodes, so there is nothing to run. Add a node, or open an example.',
  'serverMessage.graphNotFound': 'There is no saved graph called \'{name}\'. Another tab may have deleted or renamed it.',
  'serverMessage.graphNameEmpty': 'Give the graph a name, then save it.',
  'serverMessage.graphNameTooLong': 'A graph name can be at most {limit} characters. This one has {length}.',
  'serverMessage.graphNameReserved': 'A graph name cannot end in .graph or .layout, because the project uses those endings for its own files. Choose a name other than \'{name}\'.',
  'serverMessage.graphNameTaken': 'A graph called \'{name}\' already exists. Choose another name.',
  'serverMessage.graphNewerVersion': 'A newer version of CodefyUI saved \'{name}\', and this version cannot open or save it. Update CodefyUI to open it.',
  'serverMessage.exampleNotFound': 'There is no example at {path}.',
  'serverMessage.exampleUnreadable': 'The example at {path} cannot be read as a graph.',
  'serverMessage.examplePluginMissing': 'This example comes from the plugin {plugin}, which is not installed.',

  // Run log status lines (UI-generated). What a node prints is not here: it
  // is the graph's own output, the text the exported script prints too.
  // {status} is the engine's raw token, for a status this table has no line for.
  'runLog.started': 'Execution started',
  'runLog.queuedDevice': 'Queued: #{position} in the {device} queue. The run starts when the runs ahead of it finish.',
  'runLog.queuedDeviceNoPosition': 'Queued in the {device} queue. The run starts when the runs ahead of it finish.',
  'runLog.queuedSeed': 'Queued: waiting for another run to finish. A run with a fixed seed never runs alongside another run.',
  'runLog.completed': 'Execution completed successfully',
  'runLog.cancelled': 'Execution cancelled',
  'runLog.error': 'Execution error: {error}',
  'runLog.serverError': 'Execution server: {error}',
  'runLog.unknownError': 'unknown error',
  'runLog.connectFailed': 'Failed to connect to execution server',
  'runLog.node.completed': 'Node {label} completed',
  'runLog.node.skipped': 'Node {label} skipped',
  'runLog.node.interrupted': 'Node {label} interrupted',
  'runLog.node.error': 'Node {label} error: {detail}',
  'runLog.node.errorBare': 'Node {label} error',
  'runLog.node.other': 'Node {label} {status}',

  // Node palette — category labels (utils/categoryLabels.ts). The category
  // the backend sends stays the identifier; these are what a reader sees.
  'palette.category.classical': 'Classical',
  'palette.category.control': 'Control',
  'palette.category.data': 'Data',
  'palette.category.dataFlow': 'Data Flow',
  'palette.category.normalization': 'Normalization',
  'palette.category.tensorOps': 'Tensor Operations',
  'palette.category.training': 'Training',
  'palette.category.utility': 'Utility',
  'palette.start.description': 'Marks an execution entry point. Connect to the first node of a script.',

  // Keyboard Shortcuts
  'shortcuts.title': 'Keyboard Shortcuts',
  'shortcuts.close': 'Close keyboard shortcuts',
  'shortcuts.undo': 'Undo',
  'shortcuts.redo': 'Redo',
  'shortcuts.redoAlt': 'Redo (alt)',
  'shortcuts.copy': 'Copy selected nodes',
  'shortcuts.paste': 'Paste nodes',
  'shortcuts.save': 'Save graph',
  'shortcuts.delete': 'Delete selected',
  'shortcuts.commit': 'Commit (Source Control message box)',
  'shortcuts.bypass': 'Toggle bypass on selected nodes',
  'shortcuts.toggleSidebar': 'Toggle sidebar (when no node is selected)',
  'shortcuts.toggleSidebarAlways': 'Toggle sidebar (always)',
  'shortcuts.toggleSidePanel': 'Show or hide the last side panel',
  'shortcuts.quickSearch': 'Quick node search',
  'shortcuts.help': 'Show this help',
  'shortcuts.doubleClickKey': 'Double-click',

  // Training Summary
  'results.epoch': 'Epoch',
  'results.currentLoss': 'Loss',
  'results.bestLoss': 'Best',
  'results.lossCurve': 'Loss Curve',
  'results.waitingEpoch': 'Waiting for first epoch...',
  'results.epochsHeader': 'Epochs ({current}/{total})',
  'results.episode': 'Episode',
  'results.episodeReturn': 'Return',
  'results.meanReturn': 'Mean',
  'results.episodesHeader': 'Episodes ({current}/{total})',
  'results.col.loss': 'Loss',
  'results.col.valLoss': 'Val loss',
  'results.col.delta': 'Delta',
  'results.col.time': 'Time',

  // Beginner Mode
  'toolbar.beginnerMode.on': 'Beginner',
  'toolbar.beginnerMode.off': 'All Nodes',
  'toolbar.beginnerMode.title': 'Toggle beginner mode (show only basic node categories)',

  // Results Panel — expandable errors
  'results.clickToExpand': 'Show error details',
  'results.clickToHighlight': 'Highlight this node',
  'results.imageAlt': 'Node output image',
  'results.videoAlt': 'Node output clip',

  // Language
  'lang.label': 'EN',

  // Teaching Inspector — Compare Segment
  'toolbar.compareSegment': 'Compare',
  'toolbar.clearSegment': 'Clear Segment',
  'toolbar.clearActiveSegment': 'Clear Active',
  'toolbar.compareSegment.title': 'Select two nodes, then click to compare head-input with tail-output. Multiple segments can coexist; the × on each bubble removes just that one.',
  'toolbar.compareSegment.needTwo': 'Select exactly two nodes first',
  'segment.noPath': 'Segment: no path from head to tail',

  // Inspector panel
  'inspector.title': 'Inspector',
  'inspector.collapse': 'Collapse inspector',
  'inspector.expand': 'Expand inspector',
  'inspector.collapsedStub': 'INSPECTOR',
  'inspector.segmentBadge': 'SEGMENT',
  'inspector.emptyPorts': 'No ports',
  'inspector.dataExpired': 'Run data expired. Run again to capture it.',
  // Nothing is wrong yet: a node writes its captures when it returns, so
  // until then there is nothing to read rather than nothing recorded.
  'inspector.nodeRunning': 'Node is running…',
  'inspector.nodePending': 'Waiting for this node to run…',
  'inspector.nodeBypassed': 'Bypassed: this node does not run. What passes through it can be read when the run ends.',
  'inspector.nodeUnselected': 'Not selected: the Switch this node feeds does not pick its branch, so it does not run.',
  'inspector.noValue': 'No value this run',
  'inspector.capture.notInRun': 'Not in the last run',
  'inspector.capture.bypassedInRun': 'Bypassed in the last run, and nothing passed through it',
  'inspector.capture.unselectedInRun': 'Not selected by a Switch in the last run, so it did not run',
  'inspector.capture.skippedInRun': 'Skipped: a node before it failed, so it did not run',
  'inspector.capture.failedInRun': 'Failed in the last run',
  'inspector.capture.runHint': 'Run the graph to capture its values',
  'inspector.capture.fromBlock': "From the block's input: {ports}",
  // Gradients land after the whole forward pass, so this view waits on the
  // run, not on the selected node.
  'inspector.runRunning': 'Graph is running…',
  'inspector.dataExpiredBackward':
    'Run data expired. Turn on Capture gradients in Settings and run again.',
  'inspector.tensorExpired': 'Expired',
  'inspector.workerUnreachable':
    'The worker that holds this run\'s recorded outputs cannot be reached now. They can be read again once it is connected.',
  'inspector.noTensors': 'No tensors',
  'inspector.tensor.module': 'Module',
  'inspector.tensor.params': 'params',
  'inspector.empty.notRun': 'Nothing captured yet',
  'inspector.empty.notRunHint': 'Turn on Record node outputs in Settings, then run the graph',
  'inspector.empty.noSelection': 'Select a node or segment to inspect',
  'inspector.empty.noSelectionHint': 'Shift-select two nodes to compare a segment',
  'inspector.segment.inputs': 'Segment inputs ({count})',
  'inspector.segment.outputs': 'Segment outputs ({count})',
  'inspector.node.inputs': 'Inputs ({count})',
  'inspector.node.outputs': 'Outputs ({count})',
  'inspector.node.outputsEmpty': 'Run the graph to see outputs',
  'segment.removeThis': 'Remove this segment',

  // A1 — Verbose / step-trace mode
  'inspector.tabs.forward': 'Forward',
  'inspector.tabs.steps': 'Steps',
  'inspector.tabs.backward': 'Backward',
  'inspector.steps.empty': 'No steps recorded',
  'inspector.steps.from': 'From {node}',
  'inspector.steps.requireVerbose': 'Turn on Verbose internals in Settings and re-run',

  // A2 — Per-node weight persistence
  'toolbar.weights.resetAll': 'Reset All Weights',
  'toolbar.weights.resetAllConfirm': 'Reset all persisted weights for this graph?',
  'toolbar.weights.resetAllOk': 'Persisted weights cleared',
  'contextMenu.resetWeights': 'Reset Weights',
  'node.weightsPersistedBadge': 'Weights persisted',

  // A3 — Backward / gradient inspector
  'inspector.backward.empty': 'No gradients captured',
  'inspector.backward.disabled': 'Turn on Capture gradients in Settings and re-run',
  'inspector.backward.weightSection': 'Weight gradients',
  'inspector.backward.portSection': 'Output gradients',
  'inspector.backward.health.vanishing': 'vanishing',
  'inspector.backward.health.exploding': 'exploding',
  'inspector.backward.health.healthy': 'healthy',

  // Settings popover (consolidates Rec / Verbose / Persist / Backward / etc. into one panel)
  'toolbar.settings': 'Settings',
  'toolbar.settings.title': 'Open settings',
  'toolbar.settings.search': 'Search settings…',
  'toolbar.settings.section.execution': 'Execution',
  'toolbar.settings.section.recording': 'Recording & Inspection',
  'toolbar.settings.section.training': 'Training Behavior',
  'toolbar.settings.section.editor': 'Editor',
  'toolbar.settings.section.llm': 'LLM Providers',
  'toolbar.settings.section.system': 'This Server',
  'settings.device.name': 'Compute device',
  'settings.device.hint': 'Best available device: {device}',
  // The stored device is not one this server offers -- a `cuda` the browser
  // carried over from another machine, say. Used by BOTH device dropdowns
  // (the Settings select's own option, and the toolbar's "follow Settings"
  // one), so the two surfaces say the same thing about the same string.
  'settings.device.unavailable': '{device} (not on this server)',
  // The toolbar's own wording for that state. Shorter than the key above on
  // purpose -- the graph-device select is capped at 14rem, and the Settings
  // sentence appended to "Follow Settings (cuda)" clipped mid-word at the
  // part that carries the news. This says where the run lands instead; the
  // Settings row is where the sentence lives.
  'toolbar.device.followFallback': 'Follow Settings ({device} → CPU)',
  'toolbar.device.memory': '{free} / {total} GiB free',
  // Replaces the hint above in that state rather than joining it: naming CPU
  // as the best device and as the fallback is one fact printed twice.
  'settings.device.fallback': 'No {device} on this server. Runs fall back to CPU.',
  // A GPU is here and the server is running the CPU wheel, which is why the
  // list above has no GPU in it. The command follows as literal text; what a
  // switch involves is the Package Center's GPU card, not this row.
  'settings.device.gpuIdle': '{gpu} detected; this server runs the CPU build. Install:',

  // Font-size menu
  'toolbar.fontSize.title': 'Font size',
  'toolbar.fontSize.small': 'Small',
  'toolbar.fontSize.default': 'Default',
  'toolbar.fontSize.large': 'Large',

  // Settings rows
  'settings.record.name': 'Record node outputs',
  'settings.record.help': 'Saves each node\'s inputs and outputs, so the Inspector can show them.',
  'settings.verbose.name': 'Verbose internals',
  'settings.verbose.help': 'The Inspector also shows internal steps, such as Q / K / V and attention scores.',
  'settings.compare.name': 'Compare segment',
  'settings.compare.help': 'Select two nodes first.\nShows the left node\'s input next to the right node\'s output.',
  'settings.compare.actionCreate': 'Create segment',
  'settings.compare.actionClear': 'Clear active',
  'settings.compare.actionDisabled': 'Select two nodes',
  'settings.persist.name': 'Persist weights between runs',
  'settings.persist.help': 'On: each run keeps training the weights from the last run.\nOff: every run starts fresh, like Export Python.',
  'settings.persist.runNote': 'Persist weights between runs is on: these results may include training from earlier runs. Export Python trains from scratch.',
  'settings.resetWeights.name': 'Reset all weights now',
  'settings.resetWeights.help': 'The next run starts from freshly initialised weights.',
  'settings.resetWeights.action': 'Reset',
  'settings.gradients.name': 'Capture gradients',
  'settings.gradients.help': 'Also runs .backward() and keeps each layer\'s gradients for the Inspector.',
  'settings.autoLoss.name': 'Auto-synthesize loss',
  'settings.autoLoss.help': 'No Loss node in the graph? One is added for you, so .backward() can run.',
  'settings.seed.name': 'Random seed',
  'settings.seed.help': 'Same seed, same numbers on every run.\nSaved with the graph; nodes then run one at a time.',
  'settings.seed.placeholder': 'none',
  'settings.deterministic.name': 'Deterministic algorithms',
  'settings.deterministic.help': 'Asks PyTorch for reproducible kernels.\nOperations without one only warn.',
  'settings.gridSnap.name': 'Grid snap',
  'settings.gridSnap.help': 'Dragged nodes line up with the canvas grid.',
  'settings.tooltips.name': 'Show node tooltips',
  'settings.tooltips.help': 'Shows a node\'s description when you hover over it.',
  'settings.nodeMode.name': 'Node category mode',
  'settings.nodeMode.help': 'How many node categories the sidebar lists.',
  'help.about': 'About {topic}',
  'guide.count': '{n} / {total}',
  'guide.next': 'Next',
  'guide.previous': 'Previous',
  'guide.done': 'Done',
  'guide.skip': 'Skip the tour',
  'guide.welcome.title': 'Quick tour',
  'guide.welcome.body': 'A few stops, under a minute.\nUse ← → or the buttons below.',
  'guide.palette.title': 'Nodes',
  'guide.palette.body': 'The building blocks.\nDrag one onto the canvas.',
  'guide.rail.title': 'Side panels',
  'guide.rail.body': 'Switch between Nodes, saved Graphs, Templates, Plugins and Git.',
  'guide.canvas.title': 'Canvas',
  'guide.canvas.body': 'Drag from an output (right dot) to an input (left dot).\nEvery graph needs a Start node.',
  'guide.node.title': 'Node panel',
  'guide.node.body': 'Settings and values of the node you clicked.',
  'guide.run.title': 'Run',
  'guide.run.body': 'Runs the graph. Stop ends it early.',
  'guide.device.title': 'Device',
  'guide.device.body': 'Where this graph runs: CPU or GPU.',
  'guide.templates.title': 'Templates',
  'guide.templates.body': 'Ready-made examples.\nOpen one, then press Run.',
  'guide.results.title': 'Results',
  'guide.results.body': 'Log, training curves and past runs.',
  'guide.settings.title': 'Settings',
  'guide.settings.body': 'Recording, training and editor options.\nThis tour is here too.',
  'guide.help.title': 'Shortcuts',
  'guide.help.body': 'Every keyboard shortcut in one list.',
  'settings.guide.name': 'Getting started guide',
  'settings.guide.action': 'Start',
  'settings.workers.name': 'Workers',
  'settings.workers.help': 'Worker agents run graphs in a subprocess per run; the panel lists them, their devices and their runs.',
  'settings.workers.action': 'Manage',
  'settings.guide.help': 'A short tour of the main areas of the screen.',
  'settings.nodeMode.basic': 'Basic',
  'settings.nodeMode.all': 'All',
  'settings.edgeStyle.name': 'Connection style',
  'settings.edgeStyle.circuit': 'Circuit',
  'settings.edgeStyle.curve': 'Curve',
  'settings.codex.name': 'ChatGPT Codex account',
  'settings.codex.descLoggedOut': 'Sign in with ChatGPT to use the Codex provider in LLMChat.',
  'settings.codex.descPending': 'Complete sign-in in the browser tab, then return here.',
  'settings.codex.descLoggedIn': 'Signed in as {email}.',
  'settings.codex.actionSignIn': 'Sign in',
  'settings.codex.actionSignOut': 'Sign out',
  'settings.codex.actionRefresh': 'Refresh',
  'settings.codex.signInOpened': 'Opened ChatGPT sign-in in a new tab.',
  'settings.codex.signInFailed': 'Codex sign-in failed',
  'settings.codex.logoutFailed': 'Codex sign-out failed',
  'settings.codex.statusFailed': 'Codex status check failed',

  // "This Server" section (#193 item 2). /api/health has reported all of this
  // since #135; until now nothing in the editor showed it.
  'settings.health.refresh': 'Refresh',
  // The Codex row's button is also called "Refresh", and the two are only
  // distinguishable by which section they sit in — which a screen reader does
  // not read out. The accessible name says which one this is.
  'settings.health.refreshAria': 'Refresh server status',
  'settings.health.loading': 'Reading the server…',
  'settings.health.failed': 'Could not read the server status. Press Refresh.',
  'settings.health.version': 'Version',
  'settings.health.nodes': 'Nodes',
  'settings.health.presets': 'Presets',
  'settings.health.unknown': 'unknown',
  'settings.health.caches': 'Caches',
  'settings.health.cachesEmpty': 'No caches are running yet.',
  'settings.health.cache.execution_cache': 'Node outputs (per open editor)',
  'settings.health.cache.run_output_store': 'Recorded run outputs',
  'settings.health.cache.node_state_store': 'Layer weights kept between runs',
  'settings.health.cacheOf': '{used} of {budget}',
  // LLM
  'tokenizer.tokenCount': '{count} tokens',
  'tokenizer.emptyOutput': 'No tokens. The input text was empty.',
  'tokenizer.runHint': 'Run the graph to see tokens',
  'tokenizer.truncatedInline': 'showing first {shown} of {total}; see Inspector for the full list',
  'scatter.runHint': 'Run the graph to see the projection',
  'scatter.tooLargeInline': 'Too many points to preview on the node',
  'scatter.openDetail': 'Open detailed view',
  'scatter.points': '{count} points',
  'scatter.nearestToCenter': 'Nearest to view centre',
  'scatter.searchPlaceholder': 'Filter labels…',
  'scatter.noMatches': 'No labels match',
  'scatter.showAll': 'Show all',
  'scatter.hiddenCount': '{count} hidden',
  'scatter.zoomIn': 'Zoom in',
  'scatter.zoomOut': 'Zoom out',
  'scatter.resetView': 'Reset view',
  'scatter.hidePoint': 'Hide',
  'scatter.showPoint': 'Show',
  'scatter.loading': 'Loading points…',
  'scatter.loadError': "Couldn't load points: {error}",
  'scatter.notTensor': 'expected a tensor; this port holds {type}.',
  'subgraph.nodeCountOne': '1 node',
  'scatter.unavailable': 'Cannot load: this run is no longer available.',
  'scatter.noData': 'No points to display',
  'scatter.closeHint': 'Esc to close',
  'scatter.recenterHint': 'click a label to centre · drag to pan · scroll to zoom',
  'scatter.close': 'Close',
  'attention.runHint': 'Run the graph to see attention weights',
  'attention.heads': '{count} heads',
  'attention.causalMasked': 'striped cells = causally masked',
  'attention.maskRunHint': 'Run the graph to see the mask',
  'attention.tooLargeInline': 'Tensor too large for inline preview',
  'attention.viewInInspector': 'View it in the Inspector',
  'attention.viewFull': 'View full',
  // Heatmap modal. Its close button and footer hint come from the `scatter.*`
  // pair the sibling modal already uses -- one wording for one control.
  'heatmap.loading': 'Loading tensor…',
  // Lowercase because both are always read as the tail of
  // `heatmap.loadError` and never on their own; end-stopped because the
  // sentence they finish ends, the way `scatter.unavailable` does.
  'heatmap.unavailable': 'this run is no longer available.',
  'heatmap.notTensor': 'expected a tensor; this port holds {type}.',
  'heatmap.loadError': "Couldn't load: {error}",
  'heatmap.loadErrorHint': 'Re-run the graph, or shorten the input sequence.',
  'heatmap.rowNormalised': 'row-normalised colours',
  // In place of a heatmap whose tensor has more dimensions than it can draw.
  'viz.shape.tooManyDims': 'Too many dimensions for a heatmap',
  // In place of a node card that threw while drawing; the rest of the canvas works.
  'node.cardFailed': 'This node could not be drawn',
  'textInput.placeholder': 'e.g. The quick brown fox jumps over the lazy dog.',
  'textInput.charCount': '{count} chars',

  // Misc strings extracted to translate UI surfaces that previously had
  // hard-coded English (results panel collapse, empty-canvas card footer,
  // download failures, Start node label, toolbar aria, persistence quota).
  'results.expand': 'Expand panel',
  'results.collapse': 'Collapse panel',
  'empty.nodeCount': '{count} nodes',
  'node.start.label': 'Start',
  'download.failed': 'Download failed',
  'toolbar.layoutMode.aria': 'Layout mode',
  'toolbar.language.aria': 'Language',
  'persistence.quotaError': 'Could not save tabs. Browser storage is full.',
  'persistence.storageUnavailable':
    'Browser storage is not working. The tabs shown may be out of date, and new changes may not be saved. Export anything you need before closing this tab.',
  // #164: the write-side counterpart to storageUnavailable above. A save
  // still succeeded here (on the smaller fallback tier), so this is a
  // warning about reduced headroom going forward, not a data-loss notice.
  'persistence.downgraded':
    'Browser storage dropped to a smaller fallback, so large graphs may stop saving.',

  // Shared Confirm/Prompt dialog (#160): generic fallback button labels for
  // whichever call site does not override cancelText/confirmText. Every
  // real dialog in the app used to fall through to a hardcoded English
  // literal here regardless of locale.
  'dialog.cancel': 'Cancel',
  'dialog.ok': 'OK',
  'dialog.confirm': 'Confirm',

  // Per-project tab scoping (ID10): header badge + cross-project save refusal.
  // Projects (phase 4A): the toolbar chip, its dialogs, the .env consent, the
  // stale-window banner and the Runs scope.
  'projects.chip.none': 'No project',
  'projects.chip.menu': 'Project: {name}. Switch, create or clone a project',
  'projects.chip.branch': 'Git branch {branch}',
  'projects.chip.dirty': 'Uncommitted changes',
  'projects.chip.title': 'Project: {name}',
  'projects.chip.titleBranch': 'Project: {name} · branch {branch}',
  'projects.chip.titleDirty': 'Project: {name} · branch {branch} · uncommitted changes',
  'projects.menu.recent': 'Open {name}',
  'projects.menu.missing': 'The folder is gone or is no longer a project: {path}',
  'projects.menu.open': 'Open folder…',
  'projects.menu.create': 'New project…',
  'projects.menu.clone': 'Clone from a git URL…',
  'projects.menu.import': 'Put the {count} graph(s) from before projects into a project…',
  'projects.menu.sourceControl': 'Show in Source Control',
  'projects.menu.branch': 'On branch {branch}: show in Source Control',
  'projects.menu.branchDirty': 'On branch {branch}, with uncommitted changes: show in Source Control',
  'projects.dialog.close': 'Close',
  'projects.dialog.cancel': 'Cancel',
  'projects.dialog.name.invalid': 'Use 1 to 64 letters, digits, “.”, “_” or “-” (no spaces).',
  'projects.dialog.name.dot': 'A project name cannot start with “.”.',
  'projects.dialog.name.trailingDot': 'A project name cannot end with “.”.',
  'projects.dialog.name.reserved': '“{name}” is a name Windows keeps for itself; pick another.',
  'projects.error.not_found': 'That folder does not exist on the server.',
  'projects.error.not_a_directory': 'That is a file, not a folder.',
  'projects.error.not_a_project': 'That folder is not a CodefyUI project (it has no codefyui.project.toml).',
  'projects.error.invalid_manifest': 'The folder’s codefyui.project.toml cannot be read.',
  'projects.error.exists': 'A folder with that name already exists there. Pick another name, or open it.',
  'projects.error.invalid_url': 'That is not a repository URL that can be cloned.',
  'projects.error.browse_refused': 'Folders can be browsed only on the machine the server runs on. Type the full path instead.',
  'projects.dialog.open.title': 'Open a project',
  'projects.dialog.open.submit': 'Open',
  'projects.dialog.open.busy': 'Opening…',
  'projects.dialog.open.empty': 'Type the full path of a project folder, or pick one below.',
  'projects.dialog.open.recent': 'Recent projects',
  'projects.dialog.open.missing': 'missing',
  'projects.dialog.open.forget': 'Remove {name} from the recent list',
  'projects.dialog.open.forgetTitle': 'Remove from this list. The folder is not touched.',
  'projects.dialog.open.forgetShort': 'Remove',
  'projects.dialog.open.path': 'Project folder (full path on the server)',
  'projects.dialog.open.browse': 'Folders',
  'projects.dialog.open.browseIn': 'Folders in {dir}',
  'projects.dialog.open.isProject': 'project',
  'projects.dialog.open.noFolders': 'No folders here.',
  'projects.dialog.open.noBrowse': 'Browsing folders works only on the machine the server runs on. Type the full path instead.',
  'projects.dialog.create.title': 'New project',
  'projects.dialog.create.submit': 'Create and open',
  'projects.dialog.create.busy': 'Creating…',
  'projects.dialog.create.name': 'Project name',
  'projects.dialog.create.where': 'It will be created at {path}, with its own git repository.',
  'projects.dialog.clone.title': 'Clone a project',
  'projects.dialog.clone.submit': 'Clone and open',
  'projects.dialog.clone.busy': 'Cloning…',
  'projects.dialog.clone.url': 'Repository URL (https)',
  'projects.dialog.clone.hint': 'It is cloned into {root}, in a folder named after the repository. Its .env is not loaded until you agree to it.',
  'projects.dialog.clone.httpsOnly': 'Only https:// repository URLs can be cloned.',
  'projects.dialog.import.title': 'Put your graphs into a project',
  'projects.dialog.import.submit': 'Copy into the project and open it',
  'projects.dialog.import.busy': 'Copying…',
  'projects.dialog.import.intro': 'Your graphs from before projects are copied into a new project, with its own git repository.',
  'projects.dialog.import.loading': 'Reading the graphs…',
  'projects.dialog.import.graphs': '{count} graph(s), {size}',
  'projects.dialog.import.noAssets': 'The graphs use no files from the models, images or media folders.',
  'projects.dialog.import.assets': 'Also copy the {count} file(s) and folder(s) they use ({size} in all)',
  'projects.dialog.import.assetList': 'Files the graphs use',
  'projects.dialog.import.folderSize': '{size} · {count} file(s)',
  'projects.dialog.import.copyOnly': 'Everything is copied: nothing in {source} is moved or changed.',
  'projects.switch.unsavedTitle': 'Leave unsaved tabs?',
  'projects.switch.unsavedMessage': 'These tabs have unsaved changes: {names}. They stay with this project and come back when you open it again.',
  'projects.switch.unsavedConfirm': 'Switch project',
  'projects.notice.imported': 'Copied {count} graph(s) and {files} file(s) into the project. {kept} item(s) the project already had were kept.',
  'projects.notice.restart': 'These variables take effect only after the server restarts: {names}.',
  'projects.notice.lfs': 'This repository keeps some files in git LFS, which were not downloaded. Run “git lfs pull” in the project folder to get them.',
  'projects.stale.message': 'This window shows a project that is no longer open.',
  'projects.stale.reload': 'Reload',
  'projects.env.title': 'Load this project’s .env?',
  'projects.env.intro': 'Project “{project}” has a .env file with these variables. Load them into the server only if you trust where this project came from.',
  'projects.env.introChanged': 'The .env of project “{project}” changed since you last agreed to it. It now has these variables.',
  'projects.env.names': 'Variables in .env',
  'projects.env.blocked': 'never loaded',
  'projects.env.blockedHint': 'Variables marked “never loaded” could change how the server runs programs, where it installs packages from, or where its network traffic goes (PATH, PYTHON*, PIP_*, GIT_*, *_PROXY, SSL_CERT_* and others), so they are skipped.',
  'projects.env.endpoint': 'chooses a server',
  'projects.env.endpointsHint': 'Variables marked “chooses a server” can send requests, and the keys that go with them, to another server. Open the .env and check their values before you agree.',
  'projects.env.valuesHidden': 'Only the names are shown; the values never leave the server.',
  'projects.env.notNow': 'Not now',
  'projects.env.load': 'Load {count} variable(s)',
  'projects.env.loaded': 'Loaded {count} variable(s) from .env.',
  'projects.env.changed': 'The .env changed again while this was open. Reload the page to review it.',
  'projects.mods.title': 'Run this project’s mods?',
  'projects.mods.intro': 'Project “{project}” has Python code in mods/ that adds nodes to the editor.',
  'projects.mods.introChanged': 'The mods/ of project “{project}” changed since you last agreed to it. Changed files are marked.',
  'projects.mods.warning': 'These files are Python. Trusting them runs them in this CodefyUI server with your permissions. The scan result is a hint, not a sandbox.',
  'projects.mods.files': 'Files in mods/',
  'projects.mods.lines': '{count} lines',
  'projects.mods.linesOne': '1 line',
  'projects.mods.clean': 'no findings',
  'projects.mods.finding.import': 'Line {line} imports {module}: needs {capability}',
  // A capability's name in a sentence ("needs network"); the row's tooltip
  // carries pluginCenter.cap.*, which says what granting it costs.
  'projects.mods.capability.network': 'network',
  'projects.mods.capability.filesystem': 'file access',
  'projects.mods.capability.processEnv': 'process and environment access',
  'projects.mods.finding.blockedImport': 'Line {line} imports {module}, which project mods may never import',
  'projects.mods.finding.refused': 'Line {line} uses a call or attribute the scan does not allow',
  'projects.mods.finding.refusedNamed': 'Line {line} uses {construct}, which the scan does not allow',
  'projects.mods.finding.syntax': 'Line {line} is not valid Python',
  'projects.mods.finding.syntaxNoLine': 'This file is not valid Python',
  'projects.mods.finding.unreadable': 'The scan could not read this file',
  'projects.mods.neverLoaded': 'not loaded',
  'projects.mods.neverLoadedTitle': 'Never loaded: only the .py files directly in mods/nodes/ (not __init__.py) and mods/presets/*.json are read.',
  'projects.mods.diskChanged': 'mods/ changed on disk. What runs is still the version loaded before; reload to check the new contents.',
  'projects.mods.checkNow': 'Reload and check',
  'projects.mods.agentWrote': 'An agent wrote {path}. It does not run until you review mods/ and agree.',
  'projects.mods.agentWroteMany': 'An agent wrote {count} files under mods/, last {path}. None runs until you review mods/ and agree.',
  'projects.mods.reviewAndLoad': 'Review and load',
  'projects.chip.modsChanged': 'mods/ changed',
  'projects.chip.modsChangedTitle': 'mods/ changed and is not loaded. Open this menu and choose Review and load.',
  'projects.mods.needs': 'uses: {names}',
  'projects.mods.nodes': 'nodes: {names}',
  'projects.mods.duplicate': 'also defined in another file; neither loads',
  'projects.mods.added': 'new',
  'projects.mods.changed': 'changed',
  'projects.mods.removed': 'removed',
  'projects.mods.refusedTitle': 'Nothing in mods/ will load',
  'projects.mods.refused': 'mods/ holds things CodefyUI never loads (links, compiled files, packages). Remove them, then reopen the project:',
  'projects.mods.full': 'Trust these files completely (also run the files with findings)',
  'projects.mods.fullHint': 'Without this, files with scan findings are not loaded.',
  'projects.mods.unloadNote': 'Switching to another project later unloads these nodes, but unloading is not isolation: restart the server to remove them fully.',
  'projects.mods.notNow': 'Not now',
  'projects.mods.trust': 'Trust and load',
  'projects.mods.close': 'Close',
  'projects.mods.loading': 'Reading mods/…',
  'projects.mods.loaded': 'Loaded {count} node(s) from mods/.',
  'projects.mods.skipped': '{count} file(s) in mods/ were not loaded: {files}.',
  'projects.mods.changedAgain': 'mods/ changed while this was open. Review it again.',
  'projects.mods.blocked': 'mods/ holds entries that are never loaded.',
  'projects.mods.banner': 'This graph uses {count} node(s) from this project’s mods, which are not loaded. They are kept as they are; running, validating and publishing need them loaded.',
  'projects.mods.review': 'Review mods',
  'projects.menu.reviewMods': 'Review mods/',
  'projects.chip.restart': 'restart recommended',
  'projects.chip.restartTitle': 'Another project’s mods ran in this server. Unloading is not isolation: restart the server to remove them fully.',
  'node.modsNotLoaded': 'NOT LOADED',
  'node.modsNotLoaded.title': 'From this project’s mods, not loaded. Click to review mods/.',
  'projects.tabsCarried': 'Copied {count} tab(s) from before projects into this project. The originals are kept.',
  'runs.scope.label': 'Which project’s runs',
  'runs.scope.project': 'This project',
  'runs.scope.all': 'All projects',
  'runs.scope.otherTitle': 'A run of another project ({path}). Its files are available when that project is open.',
  'sidebar.graphs.inProject': 'Graphs · {project}',
  'project.save.crossProjectRefused': 'This graph belongs to another project ({origin}) and cannot be saved into the open project.',

  // format_version read policy (ID8): newer-than-this-build graphs open
  // read-only, never blocked on load. The third string is the one case where
  // read-only is not an available answer (#200 item 10): MERGING a too-new
  // template into an editable graph has no document to mark read-only, so
  // that path refuses the merge and explains the two ways forward.
  'project.readOnly.loadNotice': 'Opened read-only: this graph uses a newer format (v{version}) than this CodefyUI build.',
  'project.readOnly.saveBlocked': 'Save is disabled: this graph was written by a newer CodefyUI. Update CodefyUI to edit it.',
  'project.formatTooNew.insertRefused': 'Nothing was inserted: this template uses a newer format (v{version}) than this CodefyUI build, so merging it into your graph could quietly drop parts of it. Open it instead to view it read-only, or update CodefyUI to use it.',

  // Workspace files (.cduiworkspace): every open tab in one file. Export is
  // the last item of the toolbar's Export menu; import is the Graphs panel's
  // one Import button, which tells the two formats apart by content.
  'workspace.export': 'Workspace (.cduiworkspace)',
  'workspace.export.title': 'One file with every open tab',
  'workspace.export.empty': 'Nothing to export: every tab is empty or read-only.',
  'workspace.export.skippedReadOnly': '{count} read-only tab(s) were left out.',
  'workspace.import.success': 'Imported {count} tab(s).',
  // `{reasons}` is the distinct reasons below, joined with ", ".
  'workspace.import.partial': 'Imported {imported} of {total} tabs. Skipped: {reasons}.',
  'workspace.import.none': 'No tabs were imported: {reasons}.',
  'workspace.import.reason.invalidGraph': 'not a graph',
  'workspace.import.reason.tooManyTabs': '{max}-tab limit reached',
  // Says what happens and no more. Nothing re-links a placeholder when the
  // plugin arrives later, so this does not promise that it will.
  'workspace.import.missingTypes': 'Node types not installed here: {types}. They open as placeholders.',
  'workspace.import.moreTypes': '+{count} more',
  'workspace.import.tooNew': 'This workspace was written by a newer CodefyUI. Nothing was imported.',
  'workspace.import.invalid': 'Not a valid workspace file.',
  'workspace.import.fileTooLarge': 'The workspace file is over {mib} MiB.',

  // Plugin API v3 chrome (#132). Plugin panels and toolbar buttons supply
  // their own titles, so the host only labels the containers around them.
  'plugins.panels': 'Plugin panels',
  'plugins.moreActions': 'More plugin actions',
  'plugins.side.resize': 'Resize side panel',
  'plugins.side.resizeHint': 'Drag to resize, double-click to reset',
  'plugins.side.tabs': 'Side panels',
  'plugins.side.close': 'Close {title}',
  'plugins.side.toggle': 'Show or hide {title}',
  'plugins.side.toggleWithState': 'Show or hide {title}: {state}',
  'plugins.side.badge.attention': 'needs you',
  'plugins.side.badge.working': 'working',
  'plugins.side.badge.done': 'done',
  'plugins.side.shortcut': 'Ctrl/Cmd+Shift+X',

  // Workers panel (#776): the worker agents this server can send runs to.
  'workers.title': 'Workers',
  'workers.open': 'Workers',
  'workers.openTitle': 'Show the worker agents this server can send runs to',
  'workers.close': 'Close',
  'workers.refresh': 'Refresh',
  'workers.loading': 'Loading workers...',
  'workers.empty': 'No worker agent has connected to this server. Until one does, every run executes in this server\'s own process.',
  'workers.status.online': 'Online',
  'workers.status.degraded': 'Degraded',
  'workers.status.disconnected': 'Disconnected',
  'workers.status.draining': 'Draining',
  'workers.status.offline': 'Offline',
  'workers.status.disabled': 'Disabled',
  'workers.version': 'Version',
  'workers.version.matches': 'matches this server',
  'workers.version.differs': 'differs from this server ({server})',
  'workers.fingerprint': 'Environment',
  'workers.fingerprint.none': 'not reported',
  'workers.catalog': 'Node types',
  'workers.degraded': 'Degraded',
  'workers.degraded.heartbeat': 'heartbeat late: the agent has not reported for a while (busy, paused or cut off); three missed heartbeats disconnect it',
  'workers.degraded.node_catalog': 'its node types differ from this server\'s (see Node types)',
  'workers.catalog.matches': 'match this server',
  'workers.catalog.unknown': 'not reported: runs naming this worker are not checked, and target any skips it',
  'workers.catalog.differs': 'differ from this server: only runs naming this worker and using types it has go here',
  'workers.catalog.missing': 'Missing here ({count}):',
  'workers.catalog.extra': 'Only on the worker ({count}):',
  'workers.rejected': 'Last refused',
  'workers.rejected.from': '{when}, from {peer}',
  'workers.rejections.title': 'Refused connections',
  'workers.rejections.intro': 'Agents this server turned away since it started, including attempts to take the name of a connected worker. Fix the cause (install the same CodefyUI version, use the right name) and start the agent again.',
  'workers.mounts': 'Mounts',
  'workers.mounts.none': 'none',
  'workers.heartbeat': 'Last heartbeat',
  'workers.device.slots': 'Slots {taken} / {limit}',
  'workers.device.memory': '{free} free of {total} GiB',
  'workers.device.memoryStale': '{free} free of {total} GiB when last seen',
  // One physical card offered by several workers (#842).
  'workers.device.sameCard': 'Same physical card as {peers}',
  'workers.device.sameCard.title': 'Matched by the card UUID. Runs through any of them count against one set of slots (the smallest limit) and one memory budget.',
  'workers.device.sameCard.more': '{list}, {peer}',
  'workers.device.sameMachine': 'Same machine as {peers}',
  'workers.device.sameMachine.title': 'They run on one machine, so this is the same device. Runs through any of them count against one set of slots (the smallest limit).',
  'workers.admission.peerNotEnforced': "{peers} cannot enforce memory budgets (its agent is older), so this card admits runs by count. Update that agent to share it.",
  'workers.device.slotsLimitedBy': 'Slots {taken} / {limit} (limit of {peer})',
  'workers.device.slotsLimitedBy.title': 'This card admits under the smallest limit among the online workers that offer it. Raise that one to raise it.',
  'workers.device.policyDiffersHere': '{peers} shares this card by memory, but the card admits runs by count while this worker keeps it Exclusive.',
  'workers.device.policyDiffers': '{peers} keeps this card Exclusive, so it admits runs by count. Set every worker offering it to Shared by memory to share it.',
  'workers.device.sameCard.local': 'this server ({device})',
  // How a card admits runs (#788).
  'workers.policy.aria': 'How {device} admits runs',
  'workers.policy.title': 'Exclusive: one run at a time. Shared by memory: runs that declare a memory budget share the card while their budgets fit.',
  'workers.policy.exclusive': 'Exclusive',
  'workers.policy.shared': 'Shared by memory',
  'workers.policy.failed': 'Could not change how {name} admits runs: {error}',
  'workers.admission.line': '{headroom} fits a new budget; budgets: {running} running, {reserved} reserved',
  'workers.admission.used': '{amount} in use on the card (every process)',
  'workers.admission.reserved': '{amount} reserved for runs that have not started',
  'workers.admission.headroom': '{amount} fits a new budget',
  'workers.admission.context': 'each run also holds {amount} of CUDA context beyond its budget',
  'workers.admission.notEnforced': "This worker's agent cannot enforce memory budgets, so the card still admits one run at a time. Update the agent to share it.",
  'workers.running': 'Running',
  'workers.running.none': 'no runs',
  // One-shot workers (#790): cdui agent start --one-shot.
  'workers.oneShot': 'One-shot',
  'workers.oneShot.title': 'Started with cdui agent start --one-shot: it takes exactly one run, then exits. A run reaches it only by naming it or the one-shot pool, never through Any available.',
  'workers.oneShot.run': 'One-shot run',
  'workers.oneShot.waiting': 'waiting for a run',
  'workers.oneShot.waitingFor': 'waiting for run {id}',
  'workers.oneShot.none': 'left without a run',
  'workers.instances': 'Instances',
  'workers.instances.title': 'Several one-shot agents use this credential at once (cdui agent start --one-shot --instance, e.g. the tasks of a SLURM array). Each is listed under it as <name>.<instance> and takes one run.',
  'workers.instances.credential': 'Shared credential',
  'workers.instances.summary': 'Instances: {count} ({connected} connected, {running} running)',
  'workers.instances.remove.title': 'Revoke this credential: every instance disconnects, and the runs they are executing end interrupted',
  'workers.instance.remove.title': 'Remove this instance, which left, from the list; the credential stays enrolled',
  'workers.instance.left': 'Left',
  'workers.instances.left': '{count} instance(s) that left',
  'workers.runLink': 'Show run {id} in the Runs panel',
  'workers.drain': 'Drain',
  'workers.drain.title': 'Send no new runs to this worker; the runs it is executing finish',
  'workers.undrain': 'Undrain',
  'workers.undrain.title': 'Let this worker take new runs again',
  'workers.drain.failed': 'Could not drain {name}: {error}',
  'workers.undrain.failed': 'Could not undrain {name}: {error}',
  'workers.add': 'Add worker',
  'workers.add.title': 'Add a worker',
  'workers.add.close': 'Close',
  'workers.add.sameHost.intro': 'A worker agent runs graphs for this server, each run in a subprocess of its own, so a crash or an out-of-memory kill ends that run and nothing else. Here the agent runs on the same machine as this server.',
  'workers.add.sameHost.start': 'In a terminal on this machine, in the same install, run:',
  'workers.add.sameHost.what': 'The agent starts in the background, connects out to this server (it opens no port) with the address and session token of the last cdui start, and appears in this list within a few seconds. A run goes to it when its target names the worker.',
  'workers.add.sameHost.options': 'Options',
  'workers.add.sameHost.optName': 'the worker name (default: the hostname; lower-case letters, digits and -)',
  'workers.add.sameHost.optDevices': 'limit the GPUs it offers; the CPU is always offered',
  'workers.add.sameHost.optForeground': 'stay attached to the terminal, for systemd',
  'workers.add.sameHost.stop': 'To stop it:',
  'workers.add.copy': 'Copy',
  'workers.add.copied': 'Command copied',
  'workers.add.copyFailed': 'Could not copy; select the command and copy it by hand.',
  'workers.heartbeat.never': 'never',
  'workers.rekey': 'Re-key',
  'workers.rekey.title': 'Generate a token that gives this worker a new credential; its old one stops working',
  'workers.rekey.dialogTitle': 'Re-key {name}',
  'workers.add.rekey.intro': 'Re-key {name}: generate a token bound to this worker and run the command on its machine. The token can enroll {name} only; the old credential stops working once it is used. If the machine still has the old credential, run cdui agent forget <address> there first.',
  'workers.add.remote.token.rekeys': 're-keys {name}',
  'workers.remove': 'Remove',
  'workers.remove.title': 'Revoke this worker\'s credential and remove it from the list',
  'workers.remove.confirm': 'Confirm remove',
  'workers.remove.confirmTitle': 'It is connected: removing it disconnects it, and the runs it is executing end interrupted',
  'workers.remove.confirmNote': 'Press Confirm remove to revoke {name}\'s credential and disconnect it; the runs queued for it fail, and its agent is refused from then on.',
  'workers.remove.confirmNoteSession': 'Press Confirm remove to disconnect {name} and drop it from the list; the runs queued for it fail. Its agent uses this server\'s session token, so it connects again unless you stop it (cdui agent stop on its machine).',
  'workers.remove.confirmNoteSsh': 'Press Confirm remove to end the ssh session to {name}, revoke its credential and delete it from the SSH workers; the runs queued for it fail, and the credential and state directory it keeps on that host are removed too.',
  'workers.remove.confirmNoteAway': 'Press Confirm remove to revoke {name}\'s credential and drop it from the list; the runs queued for it fail, and its agent is refused from then on.',
  'workers.remove.confirmNoteSessionAway': 'Press Confirm remove to drop {name} from the list; the runs queued for it fail. Its agent uses this server\'s session token, so it connects again unless you stop it (cdui agent stop on its machine).',
  'workers.remove.confirmRuns': 'The runs on it now ({count}) end interrupted.',
  'workers.remove.failed': 'Could not remove {name}: {error}',
  'workers.add.mode': 'Where the worker runs',
  'workers.add.probing': 'Checking where this server can be reached from...',
  'workers.add.mode.remote': 'Another machine',
  'workers.add.mode.sameHost': 'This machine',
  'workers.add.remote.intro': 'Generate a one-time enrollment token, then run the command on the GPU machine, in a CodefyUI install of the same version. The agent trades the token for a credential of its own, stores it, and reconnects with it after every restart. It only dials out: the worker opens no port.',
  'workers.add.remote.url': 'Server address the worker dials',
  'workers.add.remote.urlHint': 'Taken from the address this page uses; edit it if the worker reaches this server another way (a VPN name, a proxy).',
  'workers.add.remote.loopbackUrl': '{url} only works on this machine. Use an address the worker can reach:',
  'workers.add.remote.loopbackUrlNone': '{url} only works on this machine: type an address the worker can reach (this machine\'s LAN address or VPN name).',
  'workers.add.remote.useSsh': 'Connect over SSH instead',
  'workers.add.remote.loopbackServer': 'This server listens on 127.0.0.1 only, so no other machine can reach it. Restart it with cdui start --host 0.0.0.0, and list a hostname in CODEFYUI_EXTRA_ALLOWED_HOSTS if the worker dials one. Anyone who can reach that port controls this server: use a trusted network.',
  'workers.add.remote.ttl': 'Valid for',
  'workers.add.remote.ttl.1h': '1 hour',
  'workers.add.remote.ttl.24h': '24 hours',
  'workers.add.remote.ttl.7d': '7 days',
  'workers.add.remote.uses': 'Uses',
  'workers.add.remote.generate': 'Generate token',
  'workers.add.remote.command': 'Run this on the worker machine. The token is shown once; the server keeps only its hash.',
  'workers.add.remote.restart': 'After a restart, cdui agent start --control <address> reconnects with the stored credential. cdui agent forget <address> deletes it.',
  'workers.add.remote.tokens': 'Enrollment tokens',
  'workers.add.remote.tokens.none': 'No enrollment tokens.',
  'workers.add.remote.state.pending': 'Pending',
  'workers.add.remote.state.expired': 'Expired',
  'workers.add.remote.state.used': 'Used',
  'workers.add.remote.token.detail': 'expires {when}, {uses} use(s) left',
  'workers.add.remote.revoke': 'Revoke',
  'workers.add.remote.delete': 'Delete',
  'workers.add.remote.tls.fingerprint': 'The command pins this server\'s certificate key with --ca-fingerprint:',
  'workers.add.remote.tls.compute': 'CodefyUI cannot read the certificate your TLS proxy presents (set CODEFYUI_TLS_CERT_FILE to show its fingerprint here). If the worker machine\'s CAs do not trust that certificate (a self-signed one, for instance), compute its fingerprint on the proxy host and add --ca-fingerprint <fingerprint> to the command:',
  'workers.add.remote.plainHttp': 'This address is plain HTTP: the worker token and the secrets in every run sent to the worker travel unencrypted. Use an https:// address (a TLS proxy) on networks you do not trust.',
  'workers.plainHttp': 'Plain HTTP',
  'workers.plainHttp.title': 'Connected over plain HTTP from another machine: its token and the secrets in its runs cross the network unencrypted',
  'workers.add.mode.ssh': 'Over SSH',
  'workers.add.ssh.intro': 'For a GPU server you reach with SSH and nothing else. This server runs ssh to it, starts the agent there, and the agent connects back through the same SSH session (a reverse tunnel), so neither machine opens a port. CodefyUI must already be installed on that server (install.sh), in the same version.',
  'workers.add.ssh.noSsh': 'No ssh command was found on this server\'s machine. Install an OpenSSH client (on Windows: the OpenSSH Client optional feature) and restart the server.',
  'workers.add.ssh.target': 'SSH target',
  'workers.add.ssh.targetHint': 'user@host, or a Host alias from this machine\'s ~/.ssh/config (a ProxyJump in it works). The key must work without a prompt: no password, and a passphrase only through ssh-agent.',
  'workers.add.ssh.port': 'Port',
  'workers.add.ssh.name': 'Worker name',
  'workers.add.ssh.namePlaceholder': 'the host name',
  'workers.add.ssh.identity': 'Identity file (optional)',
  'workers.add.ssh.identityHint': 'A private key on this server\'s machine; empty uses your ssh config and agent.',
  'workers.add.ssh.remoteCdui': 'cdui on the remote host',
  'workers.add.ssh.remoteCduiHint': 'The launcher\'s path there; empty means {path}. A plain path: ssh runs it from a non-interactive shell, which does not read your shell profile.',
  'workers.add.ssh.add': 'Add and connect',
  'workers.add.ssh.needTarget': 'Enter the SSH target (user@host).',
  'workers.add.ssh.badName': 'Worker name "{name}" may use only letters, digits and "-", starting with a letter or digit, at most 63 characters (it is stored in lower case).',
  'workers.add.ssh.reservedName': '"{name}" is reserved: pick another worker name.',
  'workers.add.ssh.added': 'SSH worker {name} added; connecting',
  'workers.add.ssh.how': 'This server keeps the ssh session open and restarts it with backoff when it ends, also after a server restart. Each start sends a one-time enrollment token on ssh\'s input, never on a command line; the agent keeps the credential it gets on the remote host. Disable stops the session; the worker\'s card shows the tunnel state and the last error.',
  'workers.add.ssh.security': 'On the remote host the tunnel is a Unix socket only your account there can open (OpenSSH 6.7 or later); here it reaches a listener of its own that answers only the agent\'s requests, each with a worker token. ssh uses the server account\'s keys and known_hosts: a host seen for the first time is trusted (StrictHostKeyChecking=accept-new; CODEFYUI_SSH_STRICT_HOST_KEY_CHECKING=yes requires a known host).',
  'workers.ssh.tunnel': 'SSH tunnel',
  'workers.ssh.state.connecting': 'Connecting',
  'workers.ssh.state.up': 'Up',
  'workers.ssh.state.failed': 'Failed',
  'workers.ssh.state.stopped': 'Stopped',
  'workers.ssh.remotePort': 'tunnel slot {port}',
  'workers.ssh.enable': 'Enable',
  'workers.ssh.enable.title': 'Start the ssh session again',
  'workers.ssh.disable': 'Disable',
  'workers.ssh.disable.title': 'Drain this worker, then end its ssh session; a run still on it is stopped: cancelled when it stops within 10 s, interrupted when the agent has to end it',
  'workers.ssh.disable.confirm': 'Confirm disable',
  'workers.ssh.disable.confirmNote': 'Disabling stops the runs on this worker now ({count}): each gets 10 s to stop and ends cancelled, or interrupted when the agent has to end it. Press Confirm disable to go ahead, or drain it first and wait.',
  'workers.ssh.output': 'Recent ssh output',
  'workers.ssh.notYet': 'Not connected yet',
  'workers.ssh.delete': 'Delete',
  'workers.ssh.delete.title': 'End the ssh session and forget this SSH worker',
  'workers.ssh.delete.confirm': 'Confirm delete',
  'workers.ssh.delete.confirmNote': 'Press Confirm delete to end the ssh session to {target} and delete {name}; the credential and state directory it keeps on that host are removed too.',
  'workers.ssh.enable.failed': 'Could not enable {name}: {error}',
  'workers.ssh.disable.failed': 'Could not disable {name}: {error}',
  'workers.ssh.delete.failed': 'Could not delete {name}: {error}',
  'workers.ssh.remotePid': 'remote agent pid {pid}',
  'workers.ssh.remotePidReattached': 'remote agent pid {pid}, re-attached after a dropped session',
  'workers.ssh.retry': 'Retry',
  'workers.ssh.retry.title': 'Try the ssh session again now, also after it stopped retrying',
  'workers.ssh.readFailed': 'Could not read the SSH workers: {error}',

  // Runs panel (#124) — the Run Service made visible: every run the server
  // owns, its queue position, its live curves and its artifacts.
  'runs.tab': 'Runs',
  'runs.empty': 'No runs yet.',
  'runs.emptyFiltered': 'No runs with this status.',
  'runs.loading': 'Loading runs…',
  'runs.refresh': 'Refresh',
  'runs.showing': '{shown} of {total}',
  'runs.filter.all': 'All',
  'runs.col.name': 'Run',
  'runs.col.status': 'Status',
  // Where a run executes (#775): this server, a worker, or any of them.
  'runs.col.worker': 'Worker',
  'runs.col.devices': 'Devices',
  // A run's memory budget on a shared card (#788).
  'runs.col.budget': 'Budget',
  'runs.budget.declared': 'Memory budget per device, declared at submit',
  'runs.budget.history': 'Memory budget per device, from the peak of run {run}',
  'runs.budget.raised': 'Memory budget per device, from the peak of run {run}: raised from the accepted estimate of {size}, which was lower',
  'runs.budget.estimate': 'Memory budget per device, a static estimate from the graph (no earlier run of it reported a peak)',
  'runs.budget.estimateShort': '{size} est.',
  'runs.budget.requested': 'Memory budget asked for; used only on a device shared by memory',
  'runs.worker.local': 'This server',
  'runs.worker.any': 'Any available',
  'runs.worker.oneShot': 'One-shot pool',
  'runs.col.started': 'Started',
  'runs.col.duration': 'Duration',
  'runs.col.loss': 'Final loss',
  'runs.unnamed': '(unnamed)',
  'runs.queuePosition': 'Queue #{position}',
  'runs.status.queued': 'Queued',
  'runs.status.running': 'Running',
  'runs.status.succeeded': 'Succeeded',
  'runs.status.failed': 'Failed',
  'runs.status.cancelled': 'Cancelled',
  'runs.status.interrupted': 'Interrupted',
  'runs.status.disconnected': 'Disconnected',
  'runs.workerDisconnected': 'worker disconnected {elapsed} ago',
  'runs.reason.workerReconnect': 'waiting for worker {worker} to reconnect',
  'runs.reason.workerDraining': 'worker {worker} is draining',
  'runs.reason.workerNoMount': 'worker {worker} has no `{mount}` mount; add `--mount {mount}=...` to its agent',
  'runs.reason.orTransfer': ', or make the run fit the transfer backend: {detail}',
  'runs.reason.anyNoWorker': 'waiting for a worker that offers {devices}',
  'runs.reason.anyNoWorkerMount': 'waiting for a worker that offers {devices} and has the `{mount}` mount',
  'runs.reason.anyUnavailable': 'waiting for a worker that offers {devices}: {detail}',
  'runs.reason.drainingOne': '{names} is draining',
  'runs.reason.drainingMany': '{names} are draining',
  'runs.reason.skippedOne': '{names} is skipped by `any` (node types missing, or not reported)',
  'runs.reason.skippedMany': '{names} are skipped by `any` (node types missing, or not reported)',
  'runs.reason.anyUnavailableBoth': 'waiting for a worker that offers {devices}: {draining}; {skipped}',
  'runs.workerMsg.wentAway': 'worker {worker} went away: {reason}',
  'runs.workerMsg.disconnected': 'worker {worker} disconnected ({reason}); the run keeps running there and waits up to {seconds} s for it to reconnect',
  'runs.workerMsg.reconnected': 'worker {worker} reconnected; the run continues',
  'runs.workerMsg.notConnected': 'worker {worker} is not connected',
  'runs.workerMsg.unreachable': 'could not reach worker {worker}: {detail}',
  'runs.workerMsg.reason.notReported': 'after reconnecting it did not report this run as still running',
  'runs.workerMsg.reason.notOnAgent': 'the reconnected agent does not have it',
  'runs.workerMsg.reason.connectionClosed': 'the connection closed',
  'runs.workerMsg.reason.shuttingDown': 'the control plane is shutting down',
  'runs.workerMsg.reason.removed': 'the worker was removed',
  'runs.workerMsg.reason.revoked': 'the worker was removed and its credential revoked',
  'runs.workerMsg.reason.noReconnect': 'worker {worker} did not reconnect within {seconds} s',
  'runs.workerMsg.reason.noHeartbeat': 'no heartbeat for {seconds} s',
  'runs.workerMsg.reason.sshStopped': 'SSH worker {worker} was stopped',
  'runs.workerMsg.transferFailed': 'cannot send this run\'s input files to worker {worker}: {detail}',
  'runs.workerMsg.removed': 'worker {worker} was removed',
  // A device the run or a node asked for and did not get (#839).
  'runs.deviceFallback.run': 'The run asked for device {requested}, which {where} does not have; it runs on {device}.',
  'runs.deviceFallback.node': 'Node {node} ({type}) is set to device {requested}, which {where} does not have; when it executes, it runs on {device}.',
  'runs.deviceFallback.nodeInRun': 'Node {node} ({type}) is set to device {requested}; this run has {cards}, so when it executes, it runs on {device}.',
  'runs.deviceFallback.nodeNoCard': 'Node {node} ({type}) is set to device {requested}; this run has no CUDA card, so when it executes, it runs on {device}.',
  'runs.deviceFallback.server': 'this server',
  'runs.deviceFallback.worker': 'this worker',
  'runs.deviceFallback.cardsOne': '1 card ({map})',
  'runs.deviceFallback.cardsMany': '{count} cards ({map})',
  'runs.deviceFallback.card': "{inRun} = the worker's {physical}",
  'runs.deviceFallback.cardJoin': '{a}, {b}',
  'runs.workerMsg.reason.sshDeleted': 'the SSH worker was deleted',
  'runs.workerMsg.reason.sshDeletedRevoked': 'the SSH worker was deleted and its credential revoked',
  'runs.workerMsg.reason.rekeyed': 'the worker was re-keyed; its old credential no longer works',
  // Wave D reasons and worker messages by code (#788, #790, #791, #793, #794).
  'runs.reason.oneShotStart': 'waiting for one-shot worker {worker} to start (cdui agent start --one-shot)',
  'runs.reason.oneShotTaken': 'one-shot worker {worker} already took run {run}; start another one-shot agent',
  'runs.reason.oneShotRunId': 'one-shot worker {worker} takes only run {run} (--run-id)',
  'runs.reason.oneShotPool': 'waiting for a one-shot worker that offers {devices} (cdui agent start --one-shot)',
  'runs.reason.memoryNoBudget': '{device} on {worker} is shared by memory and this run has no memory budget: it takes one once a run of the same graph on the same devices reports its peak, or cancel it and queue it again with target.memory_gib',
  'runs.reason.memoryWait': 'waiting for memory: needs {need}, {reasons}',
  'runs.reason.memoryNeedContext': '{need} (+{context} CUDA context)',
  'runs.reason.memoryJoin': '{a}; {b}',
  'runs.reason.card.noTotalReported': '{device} on {worker} has no memory total reported',
  'runs.reason.card.totalTooSmall': '{device} on {worker} has {total} in total',
  'runs.reason.card.heldWithoutBudget': '{device} on {worker} is held by a run without a memory budget (a run on this server, or one started before the card was shared) until it ends',
  'runs.reason.card.reservedForSet': '{device} on {worker} is reserved for an earlier run that waits for its whole device set',
  'runs.reason.card.noTotal': '{device} on {worker} reports no memory total, so it cannot admit by memory',
  'runs.reason.card.doesNotFit': '{device} on {worker} has {free} free',
  'runs.reason.card.doesNotFitRuns': '{device} on {worker} has {free} free (runs {runs})',
  'runs.reason.budgetRaised': 'memory budget raised from the accepted estimate, {from}, to {to}: an earlier run of its graph peaked above the estimate',
  'runs.reason.budgetRaisedRun': 'memory budget raised from the accepted estimate, {from}, to {to}: an earlier run of its graph (run {run}) peaked above the estimate',
  'runs.reason.withRaise': '{reason}; {raised}',
  'runs.workerMsg.s3TransferFailed': 'cannot send this run\'s input files to the S3 bucket: {detail}',
  'runs.workerMsg.storageFallback': 'worker {worker} cannot use the S3 bucket (its agent has no boto3); this run\'s files go through this server instead',
  'runs.workerMsg.adopted': 'this server restarted while the run was executing on worker {worker}; the run keeps running there and waits up to {seconds} s for the worker to reconnect',
  'runs.workerMsg.lostAfterRestart': 'this server restarted and worker {worker} no longer has the run',
  'runs.workerMsg.reason.noReconnectAfterRestart': 'it did not reconnect with the run within {seconds} s after this server restarted',
  'runs.workerMsg.reason.shutdownNotConnected': 'this server is shutting down and worker {worker} is not connected',
  'runs.queuePositionAny': 'Any queue #{position}',
  'runs.queuePositionTitle': 'Place in the line for {queue}. Runs waiting for the same card in another line (a named worker, or any available) are not counted.',
  'runs.detail.loadingLog': 'Loading events…',
  'runs.detail.peakMemoryApproximateWorker': 'Approximate: another run on this card changes this number.',
  'sweeps.col.metricsNode': 'Last value of each series this run logged; a name several nodes log shows {node}\'s value',
  'sweeps.col.metricsRun': 'Last value of each series this run logged; a name several nodes log shows one of them',
  'runs.action.cancel': 'Stop',
  'runs.action.reattach': 'Watch',
  'runs.action.delete': 'Delete',
  'runs.action.csv': 'CSV',
  'runs.action.cancelTitle': 'Request a stop',
  'runs.action.reattachTitle': 'Show this run in the Execution Log',
  'runs.action.csvTitle': 'Download metrics as CSV',
  'runs.delete.title': 'Delete run?',
  'runs.delete.message': 'The metrics, event log and artifact records for "{name}" are removed. Checkpoint files on disk are kept.',
  'runs.delete.confirm': 'Delete',
  'runs.reattach.title': 'Switch this tab to another run?',
  'runs.reattach.message': 'This tab stops showing events from run {current}. That run keeps running.',
  'runs.reattach.confirm': 'Switch',
  'runs.reattach.offline': 'Cannot reach the execution server.',
  'runs.detail.metrics': 'Metrics',
  'runs.detail.downloadCsv': 'Download CSV',
  'runs.detail.noMetrics': 'No metrics yet.',
  'runs.detail.log': 'Event log',
  'runs.detail.noLog': 'No events yet.',
  'runs.detail.artifacts': 'Artifacts',
  'runs.detail.noArtifacts': 'No artifacts yet.',
  'runs.detail.copyPath': 'Copy path',
  'runs.detail.download': 'Download',
  'runs.detail.notOnThisServer': 'On the shared mount "{label}", which this server does not hold: no path here',
  'runs.detail.copied': 'Path copied to clipboard',
  'runs.detail.copyFailed': 'Could not copy the path',
  'runs.detail.error': 'Error',
  'runs.detail.seed': 'Seed',
  'runs.detail.deterministic': 'Deterministic',
  'runs.detail.requestedDevice': 'Requested: {device}',
  'runs.detail.environment': 'Env',
  'runs.detail.environmentTitle':
    'Environment fingerprint (sha256) of the process that executed this run (this server, or the worker that ran it): {digest}',
  'runs.detail.provenance': 'Data and models',
  'runs.detail.provenance.revision': 'revision {revision}',
  'runs.detail.provenance.noRevision': 'no revision',
  'runs.detail.provenance.sha256': 'sha256 {digest}',
  'runs.detail.provenance.sha256Title': 'sha256 of the content: {digest}',
  'runs.detail.provenance.stat': 'identity {digest}',
  'runs.detail.provenance.statTitle': 'Path, size and modified time hashed together, not a content hash: {digest}',
  'runs.detail.provenance.noContent': 'content not identified',
  'runs.detail.provenance.rows': '{rows} rows',
  'runs.detail.provenance.rowsUnknown': 'rows unknown',
  'runs.detail.peakMemory': 'Peak memory {amount}',
  'runs.detail.memoryHeld': 'Memory held at end {amount}',
  'runs.detail.peakMemoryDevice': '{device}: {allocated} peak allocated',
  'runs.detail.memoryHeldDevice':
    '{device}: {held} held by the driver when the run ended, cache included (not a peak)',
  'runs.detail.peakMemoryShared': '(shared with another run in this server process)',
  'runs.detail.peakMemoryDeviceReserved':
    '{device}: {allocated} peak allocated, {reserved} peak reserved',
  'runs.detail.peakMemoryApproximate':
    'Approximate: runs in the same server process share the device, so a concurrent run on it changes this number.',
  'runs.detail.close': 'Close detail',
  'runs.nodeStatus.running': 'running',
  'runs.nodeStatus.completed': 'completed',
  'runs.nodeStatus.cached': 'cached',
  'runs.nodeStatus.skipped': 'skipped',
  'runs.nodeStatus.error': 'failed',
  'runs.nodeStatus.bypassed': 'bypassed',
  'runs.nodeStatus.unselected': 'not selected',
  'runs.detail.step': 'step',
  'runs.log.started': 'Run started',
  'runs.log.node': 'Node {node} {status}',
  'runs.log.completed': 'Run completed',
  'runs.log.failed': 'Run failed: {error}',
  'runs.log.stopped': 'Run stopped ({reason})',
  'runs.log.warning': 'Warning: {detail}',
  'runs.error.gone': 'This run no longer exists on the server.',
  'runs.toast.inProgress': '{count} run(s) still in progress. Open the Runs panel.',
  'runs.toast.cancelling': 'Stop requested.',
  'runs.toast.alreadyDone': 'That run had already finished.',
  'runs.toast.cancelFailed': 'Could not stop the run',
  'runs.toast.deleted': 'Run deleted.',
  'runs.toast.deleteFailed': 'Could not delete the run',
  'runs.toast.exportFailed': 'Could not export metrics',

  // Parameter sweeps (#140)
  'sweeps.new.title': 'New sweep',
  'sweeps.new.close': 'Close new sweep',
  'sweeps.new.name': 'Name',
  'sweeps.new.method': 'Method',
  'sweeps.new.objective': 'Objective metric',
  'sweeps.new.objectiveRequired': 'Enter an objective metric',
  'sweeps.new.objectiveNode': 'Objective node',
  'sweeps.new.objectiveAnyNode': 'Any node (only one may log it)',
  'sweeps.new.objectiveAmbiguous': '{count} nodes logged "{metric}" in the listed runs. Choose one; a variant in which several nodes log it is not ranked.',
  'sweeps.new.direction': 'Direction',
  'sweeps.new.parameter': 'Parameter',
  'sweeps.new.parameterN': 'Parameter {index}',
  'sweeps.new.addParameter': 'Add parameter',
  'sweeps.new.removeParameter': 'Remove parameter {index}',
  'sweeps.new.remove': 'Remove',
  'sweeps.new.noParams': 'This graph has no sweepable top-level parameters.',
  'sweeps.new.domain': 'Domain',
  'sweeps.new.values': 'Values',
  'sweeps.new.range': 'Range',
  'sweeps.new.minimum': 'Minimum',
  'sweeps.new.maximum': 'Maximum',
  'sweeps.new.count': 'Count',
  'sweeps.new.scale': 'Scale',
  'sweeps.new.samples': 'Samples',
  'sweeps.new.seed': 'Seed',
  'sweeps.new.seedVariants': 'Seed every variant',
  'sweeps.new.seedWarning': 'Seeded variants on this server run one at a time and can delay canvas runs. On workers they run side by side.',
  'sweeps.new.anyHint': 'Each variant goes to the next free device of this kind on a connected worker, and to this server last.',
  'sweeps.new.localHint': 'Every variant runs on this server, on this device.',
  'sweeps.new.preview': '{count} variants',
  'sweeps.new.previewOne': '1 variant',
  // The server's caps are settings a deployment may raise, so these warn and
  // do not stop Start.
  'sweeps.new.limitRuns': '{count} variants; the server allows {limit} unless CODEFYUI_MAX_SWEEP_RUNS is raised.',
  'sweeps.new.limitParams': '{count} parameters; the server allows {limit} unless CODEFYUI_MAX_SWEEP_PARAMS is raised.',
  'sweeps.new.limitValues': '{name}: {count} values; the server allows {limit} per parameter unless CODEFYUI_MAX_SWEEP_DOMAIN is raised.',
  'sweeps.new.start': 'Start sweep',
  'sweeps.new.creating': 'Starting…',
  'sweeps.method.grid': 'Grid',
  'sweeps.method.random': 'Random',
  'sweeps.direction.minimize': 'Minimize',
  'sweeps.direction.maximize': 'Maximize',
  'sweeps.scale.linear': 'Linear',
  'sweeps.scale.log': 'Logarithmic',
  'sweeps.detail.back': 'Back',
  'sweeps.detail.loading': 'Loading sweep…',
  'sweeps.detail.unnamed': '(unnamed sweep)',
  'sweeps.detail.downloadCsv': 'Download CSV',
  'sweeps.detail.stop': 'Stop sweep',
  'sweeps.detail.objective': '{metric} · {direction}',
  'sweeps.detail.objectiveNode': '{metric} from {node} · {direction}',
  'sweeps.detail.ambiguousObjective': '"{metric}" was logged by more than one node ({nodes}), so those variants are not ranked. Start a new sweep with an objective node chosen.',
  'sweeps.detail.ambiguous': 'Ambiguous',
  'sweeps.detail.runLevel': 'run level',
  'sweeps.detail.activeQueued': '{count} active or queued',
  'sweeps.detail.completed': '{count} succeeded',
  'sweeps.detail.failed': '{count} failed',
  'sweeps.detail.cancelled': '{count} cancelled',
  'sweeps.detail.interrupted': '{count} interrupted',
  'sweeps.detail.missing': '{count} missing',
  'sweeps.detail.stopping': 'Asked {count} runs to stop.',
  'sweeps.detail.stoppingOne': 'Asked 1 run to stop.',
  'sweeps.detail.stoppingUnknown': 'A stop was already requested.',
  'sweeps.detail.cooperative': 'A running node may finish its current step first.',
  'sweeps.detail.stopFailed': 'Could not stop the sweep: {error}',
  'sweeps.detail.notFound': 'This sweep no longer exists on the server.',
  'sweeps.detail.noObjective': 'No variant recorded a metric named "{metric}".',
  'sweeps.detail.noObjectiveSeries': 'No variant recorded a metric named "{metric}"; the runs recorded {names}.',
  'sweeps.detail.noObjectiveNode': 'No variant recorded "{metric}" from {node}.',
  'sweeps.detail.curves': 'Objective curves',
  'sweeps.detail.noCurves': 'No objective curves yet.',
  'sweeps.detail.variantName': 'Variant {index}',
  'sweeps.detail.best': 'Best',
  'sweeps.detail.openRun': 'Open run',
  'sweeps.detail.openParent': 'Open parent sweep',
  'sweeps.detail.unavailable': 'Unavailable',
  'sweeps.state.running': 'Running',
  'sweeps.state.cancelling': 'Stopping',
  'sweeps.state.finished': 'Finished',
  'sweeps.state.failed': 'Failed',
  'sweeps.col.rank': 'Rank',
  'sweeps.col.variant': 'Variant',
  'sweeps.col.status': 'Status',
  'sweeps.col.objective': 'Objective',
  'sweeps.col.metrics': 'Final metrics',
  'sweeps.col.run': 'Run',
  // A variant whose run never got created, or was deleted before its result was kept.
  'sweeps.status.missing': 'Missing',
  'sweeps.error.notNumber': '"{value}" is not a finite number.',
  'sweeps.error.notWhole': '"{value}" must be a whole number.',
  'sweeps.error.belowMin': '{name} must be at least {min}.',
  'sweeps.error.aboveMax': '{name} must be at most {max}.',
  'sweeps.error.notBool': '"{value}" must be true or false.',
  'sweeps.error.notOption': '"{value}" is not one of the options.',
  'sweeps.error.notSweepable': '{type} parameters cannot be swept.',
  'sweeps.error.noValues': 'Enter at least one value.',
  'sweeps.error.repeated': 'List {value} only once.',
  'sweeps.error.rangeNumericOnly': 'Only numeric parameters take a range.',
  'sweeps.error.rangeNotFinite': 'Range values must be finite numbers.',
  'sweeps.error.rangeCount': 'The count must be a whole number of at least 1.',
  'sweeps.error.rangeOrder': 'The maximum must be at least the minimum.',
  'sweeps.error.rangeLogMin': 'A logarithmic range needs a minimum above 0.',
  'sweeps.error.rangeWholeBounds': 'An integer range needs whole-number bounds.',
  'sweeps.error.noParams': 'Choose at least one parameter.',
  'sweeps.error.emptyDomain': '{address} needs at least one value.',
  'sweeps.error.samples': 'Samples must be a whole number of at least 1.',
  'sweeps.error.samplesExceedSpace': '{samples} samples asked for, but there are only {total} combinations.',
  'sweeps.error.seed': 'The seed must be a whole number from 0 to 4294967295.',

  // Node Detail Modal (#127)
  'contextMenu.openDetails': 'Open details',
  'nodeDetail.title': 'Node details',
  'nodeDetail.close': 'Close node details',
  'nodeDetail.prev': 'Previous node',
  'nodeDetail.next': 'Next node',
  'nodeDetail.position': '{index} / {total}',
  'nodeDetail.rename': 'Node name',
  'nodeDetail.renameHint': 'Enter to apply, Esc to cancel',
  'nodeDetail.parameters': 'Parameters',
  'nodeDetail.noParams': 'No parameters',
  'nodeDetail.tabs.code': 'Code',
  'nodeDetail.tabs.inputs': 'Inputs',
  'nodeDetail.tabs.outputs': 'Outputs',
  'nodeDetail.tabs.steps': 'Steps',
  'nodeDetail.tabs.backward': 'Backward',
  'nodeDetail.tabs.stats': 'Stats',
  'nodeDetail.tabs.docs': 'Docs',
  'nodeDetail.tabs.subgraph': 'Subgraph',
  'nodeDetail.code.title': 'Script',
  'nodeDetail.code.contract': 'def run(inputs, params) -> dict. Use one key per connected port (in1, in2, ...). Return {"out1": value}, or a bare value for out1.',
  'nodeDetail.code.security':
    'This check limits which libraries a script may import. Scripts run in the CodefyUI process with your permissions, and one that passes here can still be refused at run time. Only run code you trust.',
  'nodeDetail.code.inputs': 'Input ports',
  'nodeDetail.code.outputs': 'Output ports',
  'nodeDetail.code.inputCount': 'Number of input ports',
  'nodeDetail.code.outputCount': 'Number of output ports',
  'nodeDetail.code.unavailable': 'This node has no code parameter',
  'nodeDetail.code.portType': '{port} type',
  'nodeDetail.tabError': 'This tab failed to render',
  'nodeDetail.inputs.title': 'Inputs ({count})',
  'nodeDetail.outputs.title': 'Outputs ({count})',
  'nodeDetail.inputs.empty': 'No inputs connected',
  'nodeDetail.outputs.empty': 'Run the graph to see outputs',
  'nodeDetail.captures.notRun': 'Nothing captured yet',
  'nodeDetail.captures.notRunHint': 'Turn on Record node outputs in Settings, then run the graph',
  'nodeDetail.captures.recordingOff':
    'Record node outputs is off. Turn it on in Settings and run again to capture values.',
  'nodeDetail.captures.summaryTitle': 'Shapes from the last run',
  'nodeDetail.captures.noSummary': 'Not recorded',
  'nodeDetail.stats.notRun': 'No statistics yet',
  'nodeDetail.stats.loading': 'Computing…',
  'nodeDetail.stats.shape': 'Shape',
  'nodeDetail.stats.dtype': 'Dtype',
  'nodeDetail.stats.device': 'Device',
  'nodeDetail.stats.count': 'Count',
  'nodeDetail.stats.mean': 'Mean',
  'nodeDetail.stats.std': 'Std',
  'nodeDetail.stats.min': 'Min',
  'nodeDetail.stats.max': 'Max',
  'nodeDetail.stats.nan': 'NaN',
  'nodeDetail.stats.inf': 'Inf',
  'nodeDetail.stats.zeros': 'Zeros',
  'nodeDetail.stats.quantiles': 'Quantiles',
  'nodeDetail.stats.distribution': 'Distribution',
  'nodeDetail.stats.classBalance': 'Class balance',
  'nodeDetail.stats.sampled': 'sampled {size}',
  'nodeDetail.stats.sampledNote':
    'Mean, std, quantiles and the histogram use this sample; counts, min/max and class balance are exact.',
  'nodeDetail.stats.rows': 'Rows',
  'nodeDetail.stats.columns': 'Columns',
  'nodeDetail.stats.column': 'Column',
  'nodeDetail.stats.missing': 'Missing',
  'nodeDetail.stats.unique': 'Unique',
  'nodeDetail.stats.top': 'Most common',
  'nodeDetail.stats.columnsTruncated': 'Showing {shown} of {total} columns',
  'nodeDetail.stats.unsupported': 'No statistics for this value type ({type})',
  'nodeDetail.stats.notCaptured':
    'Nothing captured for this port. Turn on Record node outputs in Settings and run again.',
  'nodeDetail.docs.description': 'Description',
  'nodeDetail.docs.noDescription': 'No description',
  'nodeDetail.docs.params': 'Parameters',
  'nodeDetail.docs.noParams': 'None',
  'nodeDetail.docs.inputs': 'Input ports',
  'nodeDetail.docs.outputs': 'Output ports',
  'nodeDetail.docs.noPorts': 'None',
  'nodeDetail.docs.default': 'default',
  'nodeDetail.docs.options': 'options',
  'nodeDetail.docs.range': 'range',

  // Edge data tooltip
  'edge.viewStats': 'View stats',
  // A data wire released on a port of a type it cannot feed (#685)
  'canvas.wireRefused': '{from} cannot connect to {to}',
  'canvas.aria.nodeHelp': 'Press Enter or Space to select a node. Press Delete to remove it, or Escape to cancel.',
  'canvas.aria.nodeHelpKeyboard': 'Press Enter or Space to select a node, then move it with the arrow keys. Press Delete to remove it, or Escape to cancel.',
  'canvas.aria.nodeMoved': 'Moved the selected node {direction}. New position: x {x}, y {y}',
  'canvas.aria.dir.up': 'up',
  'canvas.aria.dir.down': 'down',
  'canvas.aria.dir.left': 'left',
  'canvas.aria.dir.right': 'right',
  'canvas.aria.edgeHelp': 'Press Enter or Space to select a connection. Press Delete to remove it, or Escape to cancel.',
  'canvas.aria.controls': 'Canvas controls',
  'canvas.aria.zoomIn': 'Zoom in',
  'canvas.aria.zoomOut': 'Zoom out',
  'canvas.aria.fitView': 'Fit the graph to the view',
  'canvas.aria.interactive': 'Lock or unlock the canvas',
  'canvas.aria.minimap': 'Minimap',
  'canvas.aria.handle': 'Port',

  // Shared plots
  'plot.noData': 'No data',
  'plot.noDistribution': 'no distribution',
  'plot.peak': 'peak {count}',

  // Chart output entries (#130)
  'chart.bar': 'Bar chart',
  'chart.series': 'series',
  'chart.unknownKind': 'This chart kind ({kind}) needs a newer editor',
  'chart.malformed': 'This {kind} chart arrived without its data',
  'nodeDetail.captures.charts': 'Charts ({count})',

  // Package Center — the keys the pack store toasts with (the panel's own
  // strings land with the panel).
  'packs.item.remove': 'Remove',
  // The accessible name, because a pack card carries one Remove button per
  // downloaded model and "Remove" three times over is one control repeated to
  // anyone navigating by name. The visible label stays the short word.
  'packs.item.removeNamed': 'Remove {item}',
  'packs.item.removeConfirm':
    'Remove "{item}"? It will be downloaded again the next time it is installed.',
  'packs.item.removed': 'Removed {item}.',
  'packs.item.removeFailed': 'Could not remove {item}',
  'packs.item.removeError': 'Could not remove {item}: {message}',
  'packs.restart.done': 'Server restarted. {pack} is ready.',
  'packs.restart.failed': 'The server restarted, but installing {pack} failed: {message}',
  // A second toast, and only when the record carried no message at all: the
  // helper that ran the install died with the old server, so its last output
  // is all that is left to go on.
  'packs.restart.failedLog': 'Last output from the installer: {log}',
  'packs.toast.installed': '{pack} installed.',
  'packs.toast.installFailed': 'Install failed: {message}',
  'packs.toast.cancelled': 'Install cancelled.',
  'packs.toast.cancelFailed': 'Could not cancel the install: {message}',
  'packs.toast.busy': 'Another install is already running.',
  // The OTHER installer holds the interpreter both write into. Said with the
  // name of the panel that is showing the job, because this panel's own
  // activity pane can only ever say nothing is running.
  'packs.toast.pluginBusy':
    'A plugin install is running. Wait for it to finish, then try again.',
  'packs.toast.openPluginCenter': 'Open Plugin Center',
  'packs.toast.needsCli':
    'This pack cannot be installed from the app. Run: {command}',
  // What `needsCli` would have said on the one server it would be lying to:
  // a LIVE install the constraints file stopped, on a server that CAN
  // restart itself. The app can finish this one — the activity banner in the
  // Package Center carries the button — so the toast says where to go rather
  // than what to type, and brings the click with it.
  'packs.toast.restartRetry':
    'The install stopped at a package the server has loaded. Restart the server from the Package Center to finish it.',
  'packs.toast.blocked': 'Install {pack} first.',
  // The two refusals a server that CAN restart still makes. Both are 409s
  // that carry a command, and `needsCli` — "cannot be installed from inside
  // the app" — would be a lie about either: the button works, just not this
  // second. So each says what is in the way and what ends it.
  'packs.toast.restartRefusedRunning': 'A graph is running. Stop it, then install.',
  'packs.toast.restartRefusedPending':
    'A restart is already pending. Wait for the server to come back.',
  'packs.toast.devRestart':
    'This pack needs a server restart, which cdui dev cannot do by itself. Use the command shown in the Package Center.',
  'packs.toast.inProgress': 'A pack is still installing. Open the Package Center to watch it.',
  'packs.toast.openCenter': 'Open Package Center',

  // Package Center — the panel itself: its chrome, the catalog copy, the
  // activity pane and the restart overlay. (The toast keys the pack store
  // fires are the block directly above.)
  'packs.title': 'Package Center',
  'packs.subtitle': 'Optional models and libraries for the LLM nodes',
  'packs.close': 'Close Package Center',
  'packs.refresh': 'Refresh pack status',
  'packs.list': 'Pack list',
  'packs.activity': 'Install activity',
  'packs.loading': 'Loading packs...',
  'packs.loadFail': 'Failed to load packs: {error}',
  'packs.unsupported':
    'This server does not support the Package Center. Update CodefyUI and restart.',
  'packs.empty': 'No optional packs are available',

  // Catalog copy, keyed by pack id. A pack this build has no string for is
  // not a bug: the panel falls back to the title and description the server
  // sent, so a newer backend still renders.
  'packs.catalog.sentence-embeddings.title': 'Sentence embeddings',
  'packs.catalog.sentence-embeddings.desc':
    'sentence-transformers and four small embedding models for the TextEmbedding and WordVector nodes',
  'packs.catalog.word-vectors.title': 'Word vectors (GloVe)',
  'packs.catalog.word-vectors.desc':
    'GloVe-50d word-vector table (400k words) for the WordVector node',
  'packs.catalog.rag.title': 'RAG stack',
  // Neither of these names what the row under it already says: the dependency
  // line carries "Requires: Sentence embeddings" with its live state, and the
  // button two rows below the GPU description reads "Install and restart".
  'packs.catalog.rag.desc':
    'Local generator model Qwen2.5-0.5B-Instruct for the HFTextGenerate node',
  'packs.catalog.gpu-torch.title': 'GPU PyTorch',
  'packs.catalog.gpu-torch.desc':
    "Switch PyTorch to the CUDA/ROCm build for this machine's GPU",

  // Pack and item state, keyed by the value the API sends.
  'packs.status.not_installed': 'Not installed',
  'packs.status.partial': 'Partly installed',
  'packs.status.installed': 'Installed',
  'packs.status.installing': 'Installing',
  'packs.status.needs_restart': 'Restart needed',
  'packs.status.failed': 'Failed',
  'packs.item.missing': 'Not downloaded',
  'packs.item.present': 'Downloaded',
  'packs.item.downloading': 'Downloading',
  'packs.item.license': 'License: {license}',

  // What a pack costs, and the buttons that spend it.
  'packs.pip': 'Python packages: {specs}',
  // Said next to the specs ONLY when it is the one thing left to do: every
  // model file is on disk and the libraries are not, which is the only reason
  // Install is alive on a card with nothing ticked. In every other state the
  // pack's own status pill already carries it.
  'packs.pipMissing': 'Python packages not installed',
  'packs.size': 'Download size: {size}',
  'packs.sizeSelected': '{size} selected',
  // The label only. The dependency's NAME is the link beside it, so the card
  // does not print it once as prose and again as a button.
  'packs.dependsOnLabel': 'Requires:',
  'packs.dependsOnMissing': 'Install {pack} first',
  // Why the Install button is dead, on its tooltip. A disabled control has to
  // say what to DO next, so this is an instruction; "to install" is dropped
  // because it restated the button it hangs off.
  'packs.selectSomething': 'Tick at least one item',
  'packs.installSelected': 'Install selected',
  'packs.cancel': 'Cancel install',
  'packs.cancelling': 'Cancelling...',
  'packs.remoteDisabled': 'Installing works only from the computer that runs the server.',
  // The server mints a new session token every time it starts, so a tab left
  // open across a restart holds one the server will refuse.
  'packs.sessionExpired': 'The server restarted. Reload the page and try again.',

  // Activity pane. `packs.activity.step.*` is keyed by the step id the job
  // sends, so an unknown step falls back to the server's own English label.
  'packs.activity.idle': 'Nothing is installing.',
  // Only the half the screen does not already show. "Pick a pack on the left"
  // described what the reader was looking at.
  'packs.activity.idleHint': 'Downloads keep going if you close this window.',
  'packs.activity.job': 'Installing {pack}',
  'packs.activity.step': 'Step {index}: {label}',
  'packs.activity.step.pip': 'Installing Python packages',
  'packs.activity.step.download': 'Downloading {item}',
  'packs.activity.step.convert': 'Preparing {item}',
  'packs.activity.step.verify': 'Verifying the installation',
  'packs.activity.progressAria': 'Install progress',
  'packs.activity.log': 'Install log',
  'packs.activity.logEmpty': 'Waiting for the first message...',
  'packs.activity.logGap': '{count} earlier log entries are no longer available. Showing what was kept.',
  'packs.activity.done': 'Installed {pack}.',
  'packs.activity.failed': 'Install failed: {message}',
  'packs.activity.cancelled': 'Install cancelled.',
  // A restart-mode job, which installs only once the server has exited. No
  // outcome: this shows before the restart, and after Return from one that
  // never started or never came back.
  'packs.activity.needsRestart': '{pack} needs a server restart to install.',
  // The same status, the opposite story. A LIVE install that hit a resolver
  // conflict stopped BEFORE it changed anything, so "Installed." would be
  // false — and the restart is what would let it start, not what would let
  // it be used.
  'packs.activity.needsRestartConflict':
    'Nothing was installed: it would replace a package the server is using. '
    + 'Restart the server to finish.',
  'packs.activity.lost': 'Lost contact with the server. Refresh to check the pack status.',
  'packs.activity.dismiss': 'Dismiss',
  // The confirm body, and the one thing that would otherwise surprise the
  // user: the helper that runs during the restart installs PACKAGES. It runs
  // from an interpreter with none of this app's downloader in it, so a pack's
  // models are still missing when the server comes back, and a second,
  // ordinary install is what fetches them.
  'packs.activity.restartAndInstallNote':
    'The server restarts to install the Python packages; download the models afterwards with a normal install.',

  // GPU PyTorch pack — the one install that swaps the wheel under the running
  // interpreter, so the user may have to run a command themselves.
  'packs.gpu.detected': 'GPU: {label}',
  'packs.gpu.none': 'No GPU detected. The CPU build of PyTorch is installed.',
  'packs.gpu.installed': 'Installed build: {variant}',
  'packs.gpu.recommended': 'Recommended build: {variant}',
  'packs.gpu.variant': 'PyTorch build',
  // A step that reports its own progress in something other than bytes: the
  // GloVe convert counts words through the download item's row, so the byte
  // caption beside it is the finished download and says nothing about this.
  'packs.item.converting': 'Converting (one time)',
  // Apple Silicon: the acceleration is in the default wheel, so the picker
  // and the button would offer an install with nothing to install. The facts
  // above it ("GPU: Apple Silicon (MPS)", "Installed build: mps") carry the
  // rest, so this is one clause.
  'packs.gpu.alreadyOptimal': 'GPU acceleration is built into the default PyTorch build.',
  // The one condition under which the button declines — and only that. That
  // the server restarts is already the button's own label and the confirm
  // dialog's question; this is the half neither of them says.
  'packs.gpu.restartNote': 'A running graph blocks the restart.',
  'packs.gpu.restartConfirm': 'Install {variant} and restart the server?',
  // One name for one act, wherever it is offered: this card's button, and the
  // activity pane's retry after a live install stopped on a resolver conflict.
  // Both restart the server and install into it, so both say the same words —
  // including in the confirm dialog each of them raises.
  'packs.gpu.installRestart': 'Install and restart',
  'packs.gpu.devMode':
    'Under cdui dev the server cannot restart itself. Run this in the backend terminal, then start it again:',
  'packs.gpu.notYet':
    'The PyTorch build cannot be switched from the app. Stop the server, then run:',
  'packs.gpu.noCommand':
    'The server provided no install command. See the README for the GPU install steps.',
  // The disclosure label wherever a command block sits under a button that
  // does the same thing: the button is the shorter way through, so the command
  // is one folded line for whoever prefers a terminal. "install" is dropped
  // because the panel around it has said so twice already.
  'packs.manualCommand': 'Manual command',
  'packs.copy': 'Copy command',
  'packs.copied': 'Copied to clipboard.',
  'packs.copyFailed': 'Could not copy. Select the text and copy it by hand.',

  // Restart overlay (`packs.restart.done` / `.failed` are with the toasts above).
  'packs.restart.title': 'Server restarting',
  'packs.restart.body': 'This page reloads by itself.',
  'packs.restart.elapsed': 'Waiting for {seconds} s',
  'packs.restart.timeout': 'The server has not come back after 10 minutes.',
  'packs.restart.notStarted': 'The server did not restart. Run this command, then reload:',
  'packs.restart.return': 'Return to CodefyUI',
  'packs.restart.reload': 'Reload now',

  // The one pack toast fired from outside the pack store: a run stopped
  // because a node needs a pack that is not installed.
  'packs.toast.missingPack': 'This run needs the {pack} pack.',

  // Where the Package Center is opened from. It shares one section with the
  // Plugin Center, so the two summaries can be read against each other
  // instead of carrying a heading each. The heading is spelled out of the
  // two names the sidebar's Custom & Plugins tab gives the same two doors
  // ("Optional packs", "Plugins"), so neither surface sends a reader looking
  // for a word the other one does not use.
  'toolbar.settings.section.packsPlugins': 'Optional Packs & Plugins',
  'settings.packs.name': 'Package Center',
  'settings.packs.desc': 'Download models and libraries for the LLM nodes.',
  'settings.packs.summary': '{installed} of {total} packs installed',
  'settings.packs.summaryInstalling': 'Installing {pack}...',
  'settings.packs.unsupported': 'Not available on this server',
  'settings.packs.action': 'Open',
  'customTab.section.packs': 'Optional packs',
  'customTab.packs.open': 'Package Center...',
  'customTab.packs.empty': 'No optional packs available',
  'customTab.packs.hint': 'Models and libraries for LLM nodes.',

  // Where the Plugin Center is opened from: the settings popover's own row,
  // beside the pack one it is modelled on, under the heading they share. The
  // sidebar's entry point is up with the rest of the Custom & Plugins tab. Every string this row shows is now its own -- it borrowed the
  // pack row's "Open" and "Not available on this server", so editing the pack
  // copy silently rewrote this row.
  'settings.plugins.name': 'Plugin Center',
  'settings.plugins.desc': 'Install teaching node packs and plugins from GitHub.',
  'settings.plugins.summary': '{installed} installed, {available} available',
  'settings.plugins.summaryInstalling': 'Installing {plugin}...',
  'settings.plugins.unsupported': 'Not available on this server',
  // The button's visible word matches the pack row's. This is its accessible
  // name: two buttons reading "Open" say nothing in a list of controls, and
  // speech input ("click Open") has to reach one of them -- so the pack row
  // keeps the bare word and this one contains it, the way
  // `paramField.installPackFor` does.
  'settings.plugins.open': 'Open',
  'settings.plugins.action': 'Open Plugin Center',

  // "This needs a pack" — said on a select option, a node, a palette entry
  // and a refused run. Every one of them names the pack, because "needs a
  // pack" without a name is not something a user can act on.
  // Short on purpose: this goes inside an `<option>` in a full-width select,
  // which clips with no ellipsis when the current value is a gated one. The
  // sentence under the select still spells out "pack" and "model".
  'paramField.needsPack': 'needs {pack}',
  'paramField.needsModel': 'needs {item}',
  'paramField.packHint': '"{option}" needs the {pack} pack.',
  'paramField.modelHint': '"{option}" needs the model {item} from the {pack} pack.',
  'paramField.packHintOthers': 'Greyed-out options need an optional pack.',
  'paramField.installPack': 'Install pack',
  // The accessible name for the same button: one config panel can show two of
  // them, and "Install pack" twice is one entry repeated to anyone navigating
  // by control. A key rather than a hardcoded "label: pack", because the
  // separator is punctuation and punctuation is translated.
  'paramField.installPackFor': 'Install pack: {pack}',
  'config.needsPack': 'Needs the {pack} pack.',
  'palette.needsPack': 'Needs pack',
  'palette.needsPack.title':
    'Needs the {pack} pack. You can drag it now and install it from the Package Center.',
  'node.needsPack': 'PACK',
  'node.needsPack.title': 'Needs the {pack} pack. Click to open the Package Center.',
  'node.paramNeedsPack': 'needs pack',
  'error.missingPack': 'This node needs the {pack} pack. Install it from the Package Center.',

  // Plugin Center. The host's own two toasts (a UI bundle that would not
  // load, the dev hot-reload) and everything the store says about an install,
  // an update, a removal or a switch. The panel's own copy arrives with the
  // panel.
  'pluginCenter.toast.frontendFailed': 'The UI of plugin "{plugin}" failed to load.',
  'pluginCenter.toast.frontendsReloaded': 'Plugin UI reloaded.',
  'pluginCenter.toast.installed': '{plugin} installed.',
  'pluginCenter.toast.updated': '{plugin} updated.',
  'pluginCenter.toast.upToDate': '{plugin} is up to date.',
  'pluginCenter.toast.removed': '{plugin} uninstalled.',
  'pluginCenter.toast.removeFailed': 'Could not remove {plugin}: {message}',
  'pluginCenter.toast.enabled': '{plugin} enabled.',
  'pluginCenter.toast.disabled': '{plugin} disabled.',
  'pluginCenter.toast.toggleFailed': 'Could not change {plugin}: {message}',
  // The change itself landed; re-reading the catalog, the node definitions
  // or the plugin UIs did not. Its own sentence, because saying "install
  // failed" about a successful uninstall is the one reading that is flatly
  // wrong.
  'pluginCenter.toast.refreshFailed':
    'Could not refresh the editor after the change: {message}',
  // NOTHING was installed. A plugin job reaches this status from one place
  // only -- the resolver refusing to replace a package the running server has
  // already loaded -- and that happens before a single file is written, so
  // the install has to be run again after the packages are in place.
  'pluginCenter.toast.needsRestart':
    'The install of {plugin} stopped: its Python packages need the server '
    + 'stopped first. The command is in the Plugin Center.',
  // No "open the Plugin Center to watch it": the toast prints that button
  // immediately to the right of this sentence, and "to watch it" is what
  // pressing it obviously does. The sibling `packs.toast.inProgress` fires
  // with no action button, so its second sentence has to stay.
  'pluginCenter.toast.inProgress': 'A plugin is still installing.',
  'pluginCenter.toast.openCenter': 'Open Plugin Center',
  'pluginCenter.toast.packBusy':
    'A pack install is running. Wait for it to finish, then try again.',
  'pluginCenter.updateFailed': 'Update failed: {message}',
  'pluginCenter.uninstall': 'Uninstall',
  // Says what is lost AND what is not: nothing uninstalls a plugin's pip
  // packages, and a user who expects the disk space back should hear so here
  // rather than after saying yes.
  'pluginCenter.uninstallConfirm':
    'Uninstall {plugin}? Graphs that use its nodes will stop running. '
    + 'Its Python packages stay installed.',
  // A bare catalog name still parses (`parseGitHubSource`), and a name this
  // build does not have gets its own refusal with the list of names that WOULD
  // work — so this one names only what the label and the placeholder do.
  'pluginCenter.source.invalid':
    'Enter owner/repo[@ref], a GitHub URL, https://host/owner/repo[@ref] on '
    + 'another git host, or a folder, .zip or .tar.gz path on the server '
    + '(/abs, ./rel, ~/x, file:///x).',

  // The panel: its chrome, what the list can be saying instead of rows, and
  // the filter over them.
  'pluginCenter.title': 'Plugin Center',
  'pluginCenter.subtitle': 'Teaching node packs and plugins from GitHub, other git hosts or a folder',
  'pluginCenter.close': 'Close Plugin Center',
  'pluginCenter.refresh': 'Refresh plugin status',
  'pluginCenter.list': 'Plugin list',
  'pluginCenter.loading': 'Loading plugins...',
  'pluginCenter.loadFail': 'Failed to load plugins: {error}',
  // Two servers, one sentence: this build predates the Plugin Center, or its
  // plugin service is not up. `pluginStore` maps the `unavailable` refusal
  // here as well — the cause differs, what the user does about it is the same,
  // and one key is one thing to keep in step across two locales.
  'pluginCenter.unsupported':
    'This server has no Plugin Center. Update CodefyUI and restart.',
  'pluginCenter.empty': 'No plugins are available',
  'pluginCenter.filter.all': 'All',
  'pluginCenter.filter.installed': 'Installed',
  // The word the rows use: the pill on every row this reveals reads
  // "Not installed" (`pluginStatus.ts` maps `available` to
  // `packs.status.not_installed`), so the filter reads the same.
  'pluginCenter.filter.available': 'Not installed',

  // Where a plugin came from. A plain third-party repository gets no chip --
  // the card prints owner/repo, and "GitHub" over a GitHub link says it twice.
  'pluginCenter.origin.builtin': 'Built-in',
  'pluginCenter.origin.official': 'Official',
  'pluginCenter.origin.local': 'Linked folder',
  // A folder or archive COPIED in through the install flow, as opposed to a
  // linked folder that loads in place.
  'pluginCenter.origin.localCopy': 'Local copy',
  'pluginCenter.homepage': 'Homepage',
  'pluginCenter.chapters': 'Lessons: {chapters}',

  // The two states a pack has no word for. The other four statuses reuse
  // `packs.status.*` and `customNodes.disabled`.
  'pluginCenter.status.removed': 'Removed',
  'pluginCenter.status.missingFiles': 'Files missing',

  // The row's buttons (`pluginCenter.uninstall` is up with its confirm).
  'pluginCenter.install': 'Install',
  'pluginCenter.enable': 'Enable',
  'pluginCenter.disable': 'Disable',
  'pluginCenter.update': 'Update',
  // The server refused an install because the plugin is already there. That
  // refusal is an offer rather than a failure, and this button accepts it.
  'pluginCenter.reinstall': 'Reinstall',

  // Installing something the catalog does not list.
  'pluginCenter.source.label': 'Install from a source',
  'pluginCenter.source.placeholder': 'owner/repo, a git URL, or a path on the server',
  // Under the box, always: the shapes the field takes. A path is read on the
  // machine the server runs on, which is the one fact a student on another
  // laptop would not guess.
  'pluginCenter.source.hint':
    'Accepts owner/repo[@ref], a GitHub URL, an HTTPS URL on GitLab, Gitea, '
    + 'Codeberg or another git host (https://host/owner/repo[@ref]), or a '
    + 'plugin folder, .zip or .tar.gz on the server (/abs/path, ./relative, '
    + '~/path, file:///path).',
  'pluginCenter.source.review': 'Review',
  'pluginCenter.source.reviewing': 'Reviewing...',
  'pluginCenter.source.fail': 'Could not fetch {source}: {message}',
  // A bare word that is not one of this build's packs. The refusal is a code
  // with no sentence in it, and no sentence written on the server could have
  // said the useful part: which names WOULD work. That list only exists in
  // the body, so the panel is what puts the two together.
  'pluginCenter.source.unknownName': 'No plugin is called "{source}".',
  'pluginCenter.source.knownNames': 'This server can install: {known}',

  // The consent screen. Nothing is installed until this has been read and
  // what it asks for has been ticked.
  'pluginCenter.review.title': 'Review before installing',
  'pluginCenter.review.author': 'Author: {author}',
  // Where a local source is, so the consent is about a place the reader can
  // check, the way a repository review names the repository.
  'pluginCenter.review.localFolder': 'Local folder: {path}',
  'pluginCenter.review.localArchive': 'Local archive: {path}',
  'pluginCenter.review.gitRepo': 'Repository: {url}',
  'pluginCenter.review.nodes': 'Nodes: {nodes}',
  'pluginCenter.review.capabilities': 'This plugin asks for:',
  // The word "capabilities" suggests a sandbox, so the caption states what
  // granting does: it records a declaration, and nothing enforces it while the
  // plugin runs.
  'pluginCenter.review.capNote':
    'Granting is a declaration. Nothing is enforced at runtime, and the '
    + 'plugin will not ask again.',
  'pluginCenter.review.grant': 'Grant these capabilities',
  'pluginCenter.review.trust': 'Trust this author to import {modules}',
  'pluginCenter.review.frontend':
    'Ships JavaScript that runs in this editor with full access.',
  // Which of the three things holds the id. The server sends a `holder`
  // discriminant plus the bare repository, because the sentence about a
  // coded refusal belongs to whoever is talking to the user, in their
  // language -- `taken_by` is an English noun phrase the CLI prints.
  'pluginCenter.error.idTakenByRoute': 'The id "{id}" is reserved by CodefyUI itself.',
  'pluginCenter.error.idTakenByPack': 'The id "{id}" is reserved for a built-in pack.',
  'pluginCenter.error.idTakenByRepo':
    'The id "{id}" belongs to {repo}, so it cannot be installed or updated from this source.',
  'pluginCenter.error.idTaken': 'The id "{id}" already belongs to another plugin.',
  // The 409 the store treats as an OFFER, said out loud: without it the only
  // sign is the Install button coming back as Reinstall.
  'pluginCenter.review.alreadyInstalled':
    '{plugin} is already installed. Reinstall replaces it with this version.',

  // One line per declared capability, each saying what granting it COSTS
  // rather than what it is called. An id this build has no line for is
  // printed as itself.
  'pluginCenter.cap.network':
    'network: reach any host, and write what it downloads to disk',
  'pluginCenter.cap.filesystem':
    'filesystem: use the file libraries (pathlib, shutil, zip/tar, sqlite3)',
  'pluginCenter.cap.processEnv':
    "process-env: the whole os module, including this process's environment "
    + 'and API keys, starting programs, deleting files',

  // The activity pane: what is running, and how it ended.
  'pluginCenter.activity.installing': 'Installing {plugin}',
  'pluginCenter.activity.updating': 'Updating {plugin}',
  'pluginCenter.activity.installed': 'Installed {plugin}.',
  'pluginCenter.activity.updated': 'Updated {plugin}.',
  'pluginCenter.activity.lost':
    'Lost contact with the server. Refresh to check the plugin status.',
  // Ends in a colon because a `CommandBlock` follows it, and the command is a
  // `uv pip install` line to run with the server STOPPED -- not a restart.
  'pluginCenter.activity.needsRestart':
    "Nothing was installed: {plugin}'s Python packages would replace one the "
    + 'server is using. Stop the server, run this, then install again:',
  'pluginCenter.activity.cliFallback': 'Or install from a terminal:',
  // What an uninstall leaves behind. Nothing removes a plugin's pip packages
  // -- not the panel, not the CLI -- so the honest ending names them and
  // hands over the line that finishes the job. Both end in a colon because a
  // command follows.
  'pluginCenter.activity.depsLeft':
    'These Python packages stay installed: {packages}. To remove them, stop '
    + 'the server and run:',
  'pluginCenter.activity.reinstall': 'To install the plugin again:',
  'pluginCenter.activity.reinstallTombstoned':
    '`cdui plugin sync` will not bring {plugin} back. To install it again:',

  // The steps of an install, in the order they run. There is no `step.deps`
  // on purpose: pip is pip, and it reuses `packs.activity.step.pip`.
  'pluginCenter.step.resolve': 'Resolving the source',
  'pluginCenter.step.download': 'Downloading',
  'pluginCenter.step.extract': 'Unpacking',
  'pluginCenter.step.verify': 'Checking the code',
  'pluginCenter.step.stage': 'Copying files',
  'pluginCenter.step.lock': 'Recording the install',
  'pluginCenter.step.reload': 'Loading the nodes',

  // The refusals whose entire body is a code: these routes answer
  // `{detail: {code: ...}}` with no message at all, so without a sentence
  // here the panel shows the raw token -- "inspection_expired".
  'pluginCenter.error.inspectionExpired': 'The review expired. Review the source again.',
  'pluginCenter.error.unknownJob': 'That install is no longer tracked. Refresh.',
  // A row for a plugin that has since been removed somewhere else: the button
  // was pressed against a catalog this tab read a while ago.
  'pluginCenter.error.notInstalled': 'This plugin is not installed any more. Refresh the list.',
  // One review at a time, server-side: this one is not about the source at
  // all, which is why it says "again" rather than anything about the repo.
  'pluginCenter.error.inspectBusy': 'Another review is still running. Try again in a moment.',
  // The three ways a source can turn out not to be a plugin this build
  // installs: the manifest, a repository or ref that is not there, and
  // GitHub itself.
  'pluginCenter.error.invalidManifest': "The plugin's manifest is invalid.",
  'pluginCenter.error.notFound': 'GitHub has no such repository or ref.',
  'pluginCenter.error.githubRateLimited':
    "GitHub's request limit was reached. Try again later, or set "
    + 'CODEFYUI_GITHUB_TOKEN on the server.',
  'pluginCenter.error.githubUnreachable': 'Could not reach GitHub.',
  // A local folder or archive. The path is read on the SERVER, which is why
  // the not-found sentence says so.
  'pluginCenter.error.localNotFound': 'Nothing at that path on the server.',
  'pluginCenter.error.sourceRefused': 'This folder or archive cannot be installed.',
  'pluginCenter.error.sourceNotSupported':
    'Only a folder, a .zip, a .tar.gz or a .tgz can be installed.',
  'pluginCenter.error.sourceTooLarge': 'This plugin is larger than the install limit.',
  'pluginCenter.error.sourceTooManyFiles': 'This plugin holds more files than the install limit.',
  'pluginCenter.error.sourceUnsafe':
    'This plugin contains a link, a device file or a path outside its folder.',
  'pluginCenter.error.sourceUnreadable': 'The archive is damaged or could not be read.',
  'pluginCenter.error.sourceLayout':
    'The archive needs cdui.plugin.toml at its root or in its one top-level folder.',
  // A repository on another git host, cloned with git on the SERVER.
  'pluginCenter.error.gitUnavailable':
    'Installing from this git host needs git on the server. Install git there '
    + 'and restart the server.',
  'pluginCenter.error.gitNotFound':
    'The git host has no such repository or ref, or it needs a login.',
  'pluginCenter.error.gitTimeout': 'The clone took too long. Try again later.',
  'pluginCenter.error.gitFailed': 'git could not clone the repository.',

  // Source Control (the sidebar's fifth tab). Parts 2 and 3 of the track:
  // status, stage / unstage / discard, commit, the commit identity, and then
  // branches, remotes, stashes, the network operations and merge resolution.
  // The history list and the diff view arrive with their own strings later, so
  // nothing here mentions them.
  'git.action.more': 'More actions',
  'git.action.identity': 'Commit identity...',
  'git.action.docs': 'Setup guide',
  'git.action.fetch': 'Fetch',
  'git.action.pull': 'Pull',
  'git.action.push': 'Push',
  'git.action.sync': 'Sync (pull, then push)',
  'git.action.publish': 'Publish Branch',
  'git.action.mergeRemote': 'Merge remote changes',
  'git.action.abortMerge': 'Abort Merge',
  'git.action.stash': 'Stash Changes...',
  'git.menu.hideLayout': 'Hide layout files',
  // Appended to the menu item above, so the count of what the filter is
  // swallowing is visible without turning it off.
  'git.menu.hiddenCount': '({count} hidden)',
  'git.branch.label': 'Branch: {name}',
  'git.branch.new': 'New Branch...',
  'git.branch.namePrompt': 'Branch name',
  'git.branch.invalid': 'Not a valid branch name',
  'git.branch.switch': 'Switch to {name}',
  'git.branch.current': 'Current',
  'git.branch.rename': 'Rename',
  'git.branch.delete': 'Delete',
  'git.branch.renamePrompt': 'New name for {name}',
  'git.branch.deleteConfirm': 'Delete branch {name}?',
  'git.branch.forceDeleteConfirm': '{name} has unmerged commits. Delete anyway?',
  'git.branch.remote': 'Remote branches',
  'git.remote.add': 'Add Remote...',
  'git.remote.namePrompt': 'Remote name',
  'git.remote.urlPrompt': 'Remote URL (https:// or git@...)',
  'git.remote.invalidUrl': 'Use an https:// or SSH URL',
  'git.remote.changeUrl': 'Change URL',
  'git.remote.remove': 'Remove',
  'git.remote.removeConfirm': 'Remove remote {name}?',
  'git.remote.empty': 'No remote yet.',
  'git.stash.messagePrompt': 'Stash message (optional)',
  'git.stash.pop': 'Pop',
  'git.stash.apply': 'Apply',
  'git.stash.drop': 'Drop',
  'git.stash.dropConfirm': 'Drop stash {name}?',
  // The dimmer half of a stash row: which branch it was made on, and when.
  // A key rather than a literal ", ", because the comma is not the same
  // character in every language.
  'git.stash.rowMeta': '{branch}, {when}',
  'git.stash.empty': 'No stashes',
  'git.section.branches': 'Branches',
  'git.section.remotes': 'Remotes',
  'git.section.stashes': 'Stashes',
  'git.section.history': 'History',
  'git.aheadBehind': '{ahead} to push, {behind} to pull',
  'git.noUpstream': 'Not published',
  'git.upstreamGone': 'Upstream deleted',
  'git.detached': 'Detached HEAD',
  'git.unborn': 'No commits yet',
  // {op} is a translated word from git.op.* below, never the wire opcode.
  'git.busy': 'Running {op}...',
  'git.op.status': 'status',
  'git.op.init': 'init',
  'git.op.stage': 'stage',
  'git.op.unstage': 'unstage',
  'git.op.discard': 'discard',
  'git.op.commit': 'commit',
  'git.op.identity': 'identity',
  'git.op.create_branch': 'create branch',
  'git.op.checkout': 'switch branch',
  'git.op.rename_branch': 'rename branch',
  'git.op.delete_branch': 'delete branch',
  'git.op.add_remote': 'add remote',
  'git.op.set_remote_url': 'change remote URL',
  'git.op.remove_remote': 'remove remote',
  'git.op.stash_push': 'stash',
  'git.op.stash_pop': 'pop stash',
  'git.op.stash_apply': 'apply stash',
  'git.op.stash_drop': 'drop stash',
  'git.op.abort_merge': 'abort merge',
  'git.op.resolve': 'resolve conflict',
  'git.op.fetch': 'fetch',
  'git.op.pull': 'pull',
  'git.op.push': 'push',
  'git.op.sync': 'sync',
  'git.op.publish': 'publish',
  'git.commit.placeholder': 'Message ({mod}+Enter to commit)',
  'git.commit.button': 'Commit',
  'git.commit.options': 'Commit options',
  'git.commit.all': 'Commit All (includes new files)',
  'git.commit.amend': 'Amend Last Commit',
  'git.commit.amending': 'Amending',
  'git.commit.amendPushed': 'Cannot amend: the last commit is already pushed',
  'git.commit.needMessage': 'Enter a message',
  'git.commit.nothingStaged': 'Nothing staged',
  'git.group.merge': 'Merge Changes',
  'git.merge.ours': 'Keep mine',
  'git.merge.theirs': 'Take incoming',
  'git.merge.mark': 'Mark resolved',
  'git.group.staged': 'Staged Changes',
  'git.group.changes': 'Changes',
  'git.group.stageAll': 'Stage All',
  'git.group.unstageAll': 'Unstage All',
  'git.group.discardAll': 'Discard All Changes',
  // A whole-tree stage/unstage/discard silently leaves symlinks that resolve
  // outside the project alone; saying so is the difference between a filter
  // and a file that quietly never changes.
  'git.group.skipped': '{count} file(s) skipped (they point outside the project)',
  'git.file.stage': 'Stage',
  'git.file.unstage': 'Unstage',
  'git.file.discard': 'Discard Changes',
  'git.file.open': 'Open changes',
  'git.status.modified': 'Modified',
  'git.status.added': 'Added',
  'git.status.deleted': 'Deleted',
  'git.status.renamed': 'Renamed',
  'git.status.copied': 'Copied',
  'git.status.typechange': 'Type changed',
  'git.status.untracked': 'Untracked',
  'git.status.conflict': 'Conflict',
  // The History section: one row per commit, its file list, and the next page.
  'git.history.loadMore': 'Load more',
  'git.history.files': '{count} file(s)',
  'git.history.copySha': 'Copy commit id',
  // What the clipboard did, said in this panel's own words rather than the
  // Package Center's. The id is IN the sentence because the live region holds
  // ONE string: two copies that produce the same text are the same text node
  // twice, which a screen reader announces exactly once.
  'git.history.copied': 'Copied {sha}',
  'git.history.copyFailed': 'Could not copy the commit id.',
  // The diff view. The scope labels are plain words rather than "working tree
  // vs index": every other label in this panel names the GROUP a row came
  // from, and the modal's title already says which file is being shown.
  'git.diff.title': 'Changes: {path}',
  // The name of the CHOICE, not of either answer: a radio group needs one,
  // and "Unified" and "Side by side" say what the answers are without ever
  // saying what the question is.
  'git.diff.view': 'View',
  'git.diff.unified': 'Unified',
  'git.diff.split': 'Side by side',
  'git.diff.close': 'Close',
  // Its own sentence, not the toolbar's "Loading...": this window is reading
  // one file's change, and the toolbar's key belongs to the graph list.
  'git.diff.loading': 'Loading changes...',
  'git.diff.scope.worktree': 'Unstaged changes',
  'git.diff.scope.index': 'Staged changes',
  'git.diff.scope.commit': 'Commit {sha}',
  'git.diff.binary': 'Binary file; no text diff.',
  'git.diff.truncated': 'Diff truncated at {kb} KB.',
  // A different cut from the one above: that one is what the SERVER sent,
  // this one is what the window draws. A patch of twenty thousand lines is a
  // second of frozen tab and nothing anybody reads in a side panel.
  'git.diff.tooManyLines': 'Showing the first {count} lines. Open the file for the rest.',
  'git.diff.empty': 'No changes',
  // git's own note, drawn on the line it is about. Without it the change is
  // two lines whose text is identical to the character.
  'git.diff.noNewline': 'No newline at end of file',
  // The summary above a graph or layout diff: what the change did to the
  // GRAPH, rather than to the lines of JSON that hold it.
  'git.gdiff.nodesAdded': '{count} node(s) added',
  'git.gdiff.nodesRemoved': '{count} node(s) removed',
  'git.gdiff.typeChanged': '{node}: type {from} -> {to}',
  'git.gdiff.param': '{node}: {param} {from} -> {to}',
  'git.gdiff.edgesAdded': '{count} edge(s) added',
  'git.gdiff.edgesRemoved': '{count} edge(s) removed',
  'git.gdiff.positionsMoved': '{count} node position(s) moved',
  'git.gdiff.more': 'and {count} more',
  'git.gdiff.noLogicChange': 'No logic change',
  'git.gdiff.unparseable': 'Could not parse as a graph',
  'git.discard.confirm': 'Discard changes to {name}?',
  'git.discard.confirmGraph': 'Discard every change to the graph {name} ({count} files)?',
  'git.graphFolder.toggle': 'Show the files of',
  'git.graphFolder.files': '{count} file(s)',
  // An untracked file has no copy anywhere, so this one says "delete" and
  // says the loss is permanent.
  'git.discard.confirmUntracked':
    'Delete {name}? It is not tracked by git and cannot be recovered.',
  'git.discard.confirmAll':
    'Discard {changed} changed file(s) and delete {untracked} untracked file(s)? '
    + 'This cannot be undone.',
  'git.discard.action': 'Discard',
  'git.merge.banner': 'Merge in progress: resolve each file, then commit.',
  // A question, like every other destructive confirm in this panel. The
  // banner's own sentence was the heading here, so a reader who pressed
  // Abort Merge got a modal telling them to resolve and commit instead --
  // and the banner is still behind it, saying the same thing twice.
  'git.merge.abortConfirm': 'Abort the merge and discard what you have resolved?',
  'git.empty.noProject': 'Source control needs a project directory.',
  'git.empty.noProjectHint': 'Create one and start the server on it:',
  'git.empty.notRepo': 'This project is not a git repository yet.',
  'git.empty.nested':
    'It sits inside another repository ({path}); initializing creates a separate one here.',
  'git.empty.init': 'Initialize Repository',
  'git.empty.gitMissing': 'git is not installed on the server computer.',
  'git.empty.gitMissingHint': 'Install it, then restart the server.',
  'git.empty.gitTooOld': 'git {version} is too old; 2.23 or newer is required.',
  'git.empty.clean': 'No changes',
  'git.identity.title': 'Commit identity',
  'git.identity.name': 'Name',
  'git.identity.email': 'Email',
  'git.identity.save': 'Save',
  'git.identity.scopeGlobal': 'from global git config',
  'git.identity.scopeLocal': 'for this project',
  'git.identity.missing': 'Not set',
  'git.toast.committed': 'Committed {sha}',
  'git.toast.initialized': 'Repository initialized',
  'git.toast.pushed': 'Pushed',
  'git.toast.pulled': 'Pulled',
  'git.toast.upToDate': 'Already up to date',
  'git.toast.fetched': 'Fetched',
  'git.toast.synced': 'Synced',
  'git.toast.published': 'Published {branch} to {remote}',
  'git.toast.stashed': 'Changes stashed',
  'git.toast.switched': 'Switched to {name}',
  'git.toast.changedOnDisk': '{count} open graph(s) changed on disk.',
  'git.toast.reload': 'Reload',
  'git.toast.reloadConfirm':
    'Reload {count} graph(s) from disk? Unsaved edits in those tabs are lost.',
  'git.toast.missingOnDisk': '{name} no longer exists on this branch.',
  'git.error.busy': 'Another git action is still running.',
  'git.error.timeout': 'git did not finish within {seconds}s.',
  'git.error.nothingToCommit': 'Nothing to commit.',
  'git.error.identityMissing': 'Set your name and email before committing.',
  'git.error.detachedHead': 'HEAD is detached; create or switch to a branch first.',
  'git.error.mergeInProgress': 'Finish or abort the merge first.',
  'git.error.authRequired': 'The server computer has no saved credentials for this remote.',
  'git.error.authRequiredHint': 'Run gh auth login (HTTPS) or set up an SSH key, then retry.',
  'git.error.network': 'Could not reach the remote.',
  'git.error.nonFastForward': 'The remote has commits you do not have. Pull first.',
  'git.error.diverged': 'Local and remote branches have diverged.',
  'git.error.conflict': 'Merge conflicts: resolve the files under Merge Changes.',
  'git.error.dirtyTree': 'Uncommitted changes would be overwritten. Commit or stash them first.',
  'git.error.noUpstream': 'This branch is not published yet.',
  'git.error.noRemote': 'Add a remote first.',
  'git.error.branchExists': 'A branch with that name already exists.',
  'git.error.signingFailed': 'Commit signing is not supported from the app.',
  'git.error.remoteExists': 'A remote with that name already exists.',
  'git.error.remoteRejected': 'The remote refused the push (a protected branch or a server rule).',
  // "Your local git configuration" against the sibling above's "The remote":
  // which end refused is the whole difference between the two keys.
  'git.error.pushConfig':
    'Your local git configuration refused this push. Check push.default and the upstream branch name.',
  // A read the server refused because git itself ignores the path -- an
  // ignored worktree file, or anything `.env`-shaped at any ref. Coded rather
  // than generic, or a 403 would show the server's English.
  'git.error.ignored': 'This file is ignored by git.',
  'git.error.notFound': 'Not found: {what}',
  'git.error.invalid': 'Invalid value.',
  'git.error.notRepo': 'Not a git repository.',
  'git.error.generic': 'git failed: {message}',
  'git.error.loadFail': 'Could not read repository status: {error}',
  // Inside a reference section, where the status is fine and one list is not:
  // "Could not read repository status" there tells the reader the wrong thing
  // failed, in the one place that knows which.
  'git.error.listFail': 'Could not read {what}: {error}',
  'git.error.dismiss': 'Dismiss',
  'git.error.details': 'Details',
  // The Studies panel (#343).
  'studies.open': 'Studies',
  'studies.openTitle': 'Show the durable studies on this server; a study keeps running when the tab that started it closes',
  'studies.title': 'Studies',
  'studies.close': 'Close',
  'studies.refresh': 'Refresh',
  'studies.loading': 'Loading studies...',
  'studies.empty': 'No studies yet. A study is submitted with POST /api/studies, or by a plugin such as Graph Copilot.',
  'studies.unnamed': 'Unnamed study',
  'studies.col.name': 'Name',
  'studies.col.status': 'Status',
  'studies.col.owner': 'Submitted by',
  'studies.col.progress': 'Progress',
  'studies.col.created': 'Created',
  'studies.owner.core': 'API',
  'studies.progress': '{done} of {total}',
  'studies.listed': 'Showing the newest {shown} of {total} studies.',
  'studies.action.open': 'Open',
  'studies.action.openTitle': 'Open {name}',
  'studies.back': 'Back to studies',
  'studies.status.queued': 'Queued',
  'studies.status.running': 'Running',
  'studies.status.cancel_requested': 'Cancelling',
  'studies.status.succeeded': 'Finished',
  'studies.status.failed': 'Failed',
  'studies.status.cancelled': 'Cancelled',
  'studies.status.interrupted': 'Interrupted',
  'studies.status.halted': 'Halted',
  'studies.attempt.pending': 'Pending',
  'studies.attempt.submitting': 'Submitting',
  'studies.attempt.queued': 'Queued',
  'studies.attempt.running': 'Running',
  'studies.attempt.succeeded': 'Succeeded',
  'studies.attempt.failed': 'Failed',
  'studies.attempt.cancelled': 'Cancelled',
  'studies.attempt.interrupted': 'Interrupted',
  'studies.attempt.lost': 'Lost',
  'studies.attempt.timed_out': 'Timed out',
  'studies.detail.loading': 'Loading study...',
  'studies.detail.notFound': 'This study no longer exists.',
  'studies.detail.objective': 'Objective: {metric} of node {node}, {direction}',
  'studies.direction.minimize': 'lower is better',
  'studies.direction.maximize': 'higher is better',
  'studies.detail.meta': '{variants} variants x {repetitions} repetitions, seed {seed}',
  'studies.detail.owner': 'Submitted by the plugin {owner}',
  'studies.detail.interrupted': 'The study is waiting for a resume: the server restarted or a child run was stopped outside the study. Completed repetitions are kept and are not run again.',
  'studies.action.cancel': 'Cancel study',
  'studies.action.resume': 'Resume',
  'studies.action.resumeBudget': 'Resume with this budget',
  'studies.action.failed': 'The server refused: {error}',
  'studies.halt.max_runs': 'Halted: budget.max_runs is used up ({used} of {limit} runs submitted), {unfinished} repetition(s) unfinished. Every result so far is kept. Raise the budget to resume.',
  'studies.halt.max_active_seconds': 'Halted: budget.max_active_seconds is used up ({used} s of {limit} s), {unfinished} repetition(s) unfinished. Every result so far is kept. Raise the budget to resume.',
  'studies.halt.other': 'Halted by the budget {budget}. Every result so far is kept.',
  'studies.budget.title': 'Budget',
  'studies.budget.runs': 'Runs submitted',
  'studies.budget.parallel': 'In flight',
  'studies.budget.activeSeconds': 'Active time',
  'studies.budget.runSeconds': 'Per-run limit',
  'studies.budget.longest': 'longest running {value} s',
  'studies.budget.unlimited': 'no limit',
  'studies.budget.ofLimit': '{used} of {limit}',
  'studies.budget.seconds': '{value} s',
  'studies.budget.exhausted': 'used up',
  'studies.budget.maxRuns': 'Max runs',
  'studies.budget.maxActiveSeconds': 'Max active seconds',
  'studies.budget.invalid': 'Enter a whole number of runs of at least 1 and a number of seconds above 0, or leave a field empty for no limit.',
  'studies.rankings.title': 'Rankings',
  'studies.rankings.empty': 'No variant is ranked yet. A variant is ranked once every repetition succeeded and recorded the objective.',
  'studies.col.rank': 'Rank',
  'studies.col.variant': 'Variant',
  'studies.col.mean': 'Mean',
  'studies.col.std': 'Std',
  'studies.col.count': 'Count',
  'studies.col.tie': 'Tie',
  'studies.tie': 'Tie with {labels}',
  'studies.variants.title': 'Repetitions',
  'studies.col.repetition': 'r{n}',
  'studies.col.eligible': 'Ranked',
  'studies.variant.ineligible': 'Not ranked: {reasons}',
  'studies.variant.eligible': 'Yes',
  'studies.reason.status': 'r{n} {status}',
  'studies.reason.noValue': 'r{n} recorded no objective',
  'studies.attempt.title': 'Attempt {attempt}, seed {seed}, run {run}',
  'studies.attempt.retries': 'attempt {attempt}',
  'studies.attempt.openRun': 'Open the run of {label} r{n}',
  'studies.events.title': 'Event log',
  'studies.events.empty': 'No events yet.',
} as const;

export type TranslationKey = keyof typeof en;
export default en;
