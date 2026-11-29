# Event Log Knowledge Graph Construction

A tool that turns event logs (XES or CSV) into **knowledge graphs** in RDF.
You pick a file, check the columns it found, choose which parts the graph
should have, and get a Turtle or N-Triples file. There are no mapping rules,
queries or scripts to write.

The tool was developed as part of the bachelor thesis *Event Log Knowledge
Graph Construction: An Automated Pipeline from CSV and XES Event Logs to RDF
Graphs* at the Technical University of Munich, School of Computation,
Information and Technology (2026).

**Documentation:** this README describes how to use the tool.
[ARCHITECTURE.md](ARCHITECTURE.md) explains how the code is organised and
what each module promises the next, [CONTRIBUTING.md](CONTRIBUTING.md) how
to set it up for development, run the tests and extend it.

## What the tool does

```mermaid
flowchart LR
    A["Event log<br/>XES or CSV"] --> B["1 Preprocessing<br/>load and clean"]
    B --> C["2 Mapping<br/>generate YARRRML and<br/>run it with RMLMapper"]
    C --> D["3 Export<br/>Turtle or N-Triples"]
```

1. **Preprocessing.** The tool reads the log, finds the columns for case,
   activity, timestamp and resource, reads the timestamps and cleans the data.
   What it can tell from the data for certain, it decides itself, and it says
   how it knows. It only asks where the data leaves a question open.
2. **Mapping.** From the cleaned table the tool writes a mapping in
   **YARRRML**, a language that describes how the rows of a table become nodes
   and edges. The mapping is run by **RMLMapper**, an established tool for
   such mappings.
3. **Export.** The graph is saved as a file. On request three more files go
   next to it: the cleaned log as CSV, the ontology (`vocab.ttl`) that
   describes the terms the graph uses, and a report (`.md`) on what the
   preprocessing did and what the graph looks like. The report ends with the
   command that repeats the same run without the interface (see "Command
   line"). For logs whose graph does not fit in memory, the mapping writes the
   triples straight into an N-Triples file, compressed with gzip if you like
   (see "Large logs").

## Getting started

Install three things by hand once: **Python 3.12** (on Windows, tick "Add
python.exe to PATH" during installation), **Java 21 or newer**
([Adoptium](https://adoptium.net/)) and **Node.js**
([nodejs.org](https://nodejs.org/)). On Debian or Ubuntu the package manager
does all of it:

```bash
sudo apt install python3 python3-venv openjdk-21-jre nodejs npm
```

Then start the tool:

| | |
|---|---|
| macOS | double-click `start.command` |
| Windows | double-click `start.bat` |
| Linux | run `sh start.sh` in a terminal in the project folder |

On the first start the script sets up everything else: its own Python
environment in `.venv` with the tested package versions from
`requirements.txt`, and RMLMapper 8.1.0, yarrrml-parser 1.12.2 and Graphviz
(for the preview) in `tools/` (about 200 MB to download). This takes a few
minutes. Then the tool opens in the browser, and every later start goes
straight there.

The terminal window that opens stays open while you work. Closing it (or
Ctrl+C) stops the tool. If Python, Java or Node.js is missing, the script says
what is missing and where to get it. The tool can only be reached from this
computer (`localhost`).

Note for macOS: if you download the repository as a ZIP instead of using
`git clone`, open `start.command` the first time with right-click → "Open".
`start.sh` is tested on Ubuntu 24.04. `start.bat` has not been tried on a real
Windows machine yet.

## The interface

A guided flow in four steps. A light band at the top holds the name, the step
bar and, on step 1, three sentences on what the tool is for and how the four
steps go.
Parts where there is nothing to decide for the loaded log show no controls.

1. **Load.** Pick a log from the list of files under `data/` or type a path.
   Without a log of your own, "Try the example log" loads
   `examples/loan_applications.csv`, 20 made-up loan applications.
   The tool reads XES (also `.xml` and `.gz`), CSV, and ZIP files with exactly
   one log. It finds the separator and encoding of a CSV itself and says what
   it read the file with. If no separator splits every line the same way, it
   names the lines that differ and asks. Numbers stay as the file writes them:
   a column with leading zeros (`007`, `01067`) stays text, and whole numbers
   with gaps stay whole numbers (`5`, not `5.0`).
2. **Preprocessing.**
   * *Columns:* case, activity, timestamp and resource are detected and can be
     changed ("Which column is which"). An icon on each role says whether it
     is decided, may stay open (resource) or needs a choice.
   * *Checks:* the four checks below are tabs, one of them visible at a time,
     each with the same kind of icon in its title. On a narrow screen the tabs
     become buttons. The first check with a question is open, otherwise the
     first one with a choice. Inside a tab each finding is a block of its own
     with the same icon: done without asking, optional, or a question.
   * *Timestamps:* the tool reads from the values whether the day or the month
     comes first (`25.09.2013` can only be day first). It only asks when no
     value decides it, when numbers fit no unit of time, or when times have no
     time zone. If a column holds times with an offset and times without
     one, the ones without are read in the chosen zone, and a warning says so.
   * *Filters:* keep only COMPLETE events, or single subprocesses such as
     `A_`, `O_` and `W_` in BPI 2012. Each filter appears only if the log has
     what it filters. Folded away below, for every log, a regular expression
     can choose the activities instead: the whole name must match
     (`(A_|W_).*` keeps two subprocesses, `(?i)` ignores upper and lower
     case), and the line below the field names what it keeps and leaves out.
   * *Activity names:* spellings that differ only in spaces are merged.
     Spellings that differ only in upper and lower case are merged if you ask
     for it, for every such activity or one activity at a time.
   * *Duplicates and missing values:* duplicate events stay by default, but
     the tool shows how many there are and offers to remove them. Placeholders
     such as `NONE` or `-` count as a missing resource. Events without case,
     activity or timestamp are dropped.
   * *Result:* the main figures and, below them, why they changed: one line
     for each step that removed events, naming the tab that did it, and one
     for merged activity names. Then "The log at a glance" (resources, events per
     case, how long cases last, time span, start and end activities), what the
     preprocessing did, and warnings, for example when the case and resource
     columns look swapped or a number column is chosen as the activity. A row
     says how many events share their case and timestamp. Their order follows
     the file, not the time. If you choose a column for a role other than the
     one with the standard name (a second timestamp, say), a line says under
     which name the displaced column carries on (`time:timestamp (original)`).
3. **Mapping.**
   * *Columns:* which attribute columns go into the graph. Each column is a
     button that is on (with a tick) or off. The ordinary columns come first,
     with their number of values. Below them, the group "Add little to the
     graph" holds the columns that cost many triples and say nothing about the
     process, each with its reason (always the same value, a different value
     in almost every event, empty). The group can be left out as a whole, and
     empty columns are off from the start. The base IRI of the instances is
     under "Advanced", and with it *short IRIs* for the Turtle file: `case:1001`
     instead of the full IRI, events and values relative to the base
     (`@base`). Any RDF tool reads the same graph with full IRIs, only the
     file gets smaller (BPI 2012, Full: 155 MB instead of 222 MB, read back
     triple for triple the same graph).
   * *Building blocks* (see below): a preset (Minimal, Standard or Full, each
     with the expected size on the loaded log; a line below says what the
     chosen one holds and how much larger it is than the next smaller one),
     then two questions. How is
     each value stored (Literal, Per value, Per event)? And which edges are
     made (trace, directly-follows, across cases, link back to case, case order)?
     Each line says what it creates on this log ("24 different values in
     262,200 events", "up to 249,113 edges"). A checkbox
     that cannot be ticked is drawn as locked, says why, and its tooltip says
     how to unlock it. Under each form you can open the Turtle
     lines it writes for the first event of the preview. Explanations with an
     example are collapsed below ("What Literal, Per value and Per event mean",
     "How to read the graph schema" and others).
   * *Graph schema:* next to the settings it shows at once which structure
     the choice gives. The parts changed last fade in. Each kind of value has
     a colour, in the schema and on its control. A line below the schema
     explains the shapes that are drawn at the moment (filled, outlined,
     dashed, the loop), and so does a line below the preview. In a narrow
     window the schema stands above the settings.
   * *Preview:* one to three cases from the log that start one after the
     other, with their first events. They go through the same chain as the
     whole log later (table, yarrrml-parser, RMLMapper). A dashed frame holds
     what exists for one case only, and shared nodes lie outside it. Graphviz
     draws the preview on the server, the browser only shows the finished
     picture. It appears at its natural size and scrolls sideways. Below it
     is the same excerpt as Turtle, with short IRIs when they are chosen. The
     generated YARRRML can be viewed and downloaded.
   * *Output:* the graph is built in memory ("Graph in memory", the default)
     or written **straight into a file** (N-Triples, for large logs, `.nt.gz`
     if you like). The preset bar names about how many triples each preset
     gives on this log and how much larger it makes the graph than the one
     before it (an estimate: within 0.2% on BPI 2012, up to about 15% too
     high on logs of a few hundred events). Before the run, a warning appears
     only when the graph may not fit into this computer's memory, or in file
     mode onto the disk, or when the run will take several minutes.
   * *Run:* a progress bar says what the tool is doing and about how long it
     will take ("Creating the triples, part 3 of 8 · about 1 min left").
     "Stop the run" ends it after the current part and keeps nothing.
   * *Result:* after a run in memory, the tool compares the figures in the
     graph with figures it counts in the preprocessed log on its own: events,
     cases, edges of the trace (events − cases), `caseFollows` (cases − 1),
     nodes per kind of value and the like. The process map is checked pair by
     pair against the directly-follows graph that pm4py finds. If all figures
     agree, one line says so, and the table is collapsed below it. Another
     table lists the columns with missing values and what the graph lacks for
     those events.
4. **Export.** Turtle, and on request the CSV, the ontology and the report
   next to it. When the tool runs on your own computer, all files go straight
   to your Downloads folder by default (the file name can be changed), or to a
   path of your choice (suggested: `exports/<log>.ttl`, following the loaded
   log). When it runs on a server, the result has a button for each file that
   downloads it in the browser (up to 500 MB). In file mode the graph is
   already on disk, and this step only writes the files next to it. A file
   name that would replace the loaded log or another file of the same export
   is refused, for example a CSV next to the graph with the name of the
   source CSV.

The step bar at the top takes you back at any time without losing a result.
Only what changed is computed again. If you change the settings of step 2 or
3 and go on without running it again, the later steps say that they still
work on the result of the last run, and the sidebar marks the step with
"settings changed". "Load another log" in the last step (or
"Start over" in the sidebar) starts from the beginning.

## The graph

This is a case from BPI Challenge 2012 with its first two events, with the
preset `full`, together with the case that starts next. The picture is the
one the preview in the mapping step shows. The dashed frame holds what exists
for this case only:

![A case from BPI 2012 with two events and their activities, resources, timestamps and attribute values](assets/beispiel-case.svg)

* A **case** contains its **events** (`contains`, and back with `hasCase`)
  and points to the case that starts next (`caseFollows`).
* Each event points to its **activity**, **resource** and **timestamp**.
* Every other column of the log becomes an **attribute value**
  (`elkg:AttributeValue`), on the event as on the case. `attributeType` says
  which column it is, and `elkg:value` holds the value itself. A new data set
  therefore brings new nodes, but never new terms.
* `directlyFollows` links consecutive events of a case, and likewise their
  activities, resources, timestamps and attribute values.

Equal values share one node (the form "Per value"). `A_SUBMITTED` occurs in
13,087 events of BPI 2012 and is still a single node. That is why the
`directlyFollows` chain over the activities becomes the process map: 249,113
transitions turn into 125 edges between 24 activities.

## Building blocks and presets

Case and event are always in the graph. Everything else can be set on its
own: for each kind of value the form in which it is stored, and the edges.
Three presets are the quick choice:

| Building block | Forms | `minimal` | `standard` | `full` (default) |
|---|---|---|---|---|
| Activity | Literal, Per value, Per event | Per value + directly-follows | Per value + directly-follows | Per value + directly-follows |
| Resource | Literal, Per value, Per event | Literal | Per value + directly-follows | Per value + directly-follows |
| Timestamp | Literal, Per value, Per event | Literal | Literal | Per value + directly-follows |
| Attributes | Literal, Per value, Per event | Per value | Per value + directly-follows | Per value + directly-follows |
| Trace: event → next event (`directlyFollows`) | on, off | on | on | on |
| Across cases: last event → first event of the next case | on, off | off | off | off |
| Link back to case: event → its case (`hasCase`) | on, off | off | on | on |
| Case order: case → next case (`caseFollows`) | on, off | off | on | on |

* **Literal:** the value is written on the event itself, as a typed literal
  (`elkg:activityValue`, `elkg:resourceValue`, `elkg:timestampValue`,
  `attr:<column>`). No edge can start from it, so an activity kept as a
  literal gives no process map. That is why every preset keeps activities as
  nodes.
* **Per value:** equal values share one node. **directly-follows** links the
  nodes along the events of a case (`elkg:directlyFollows`), as the **trace**
  links the events themselves. Equal values also share the edges, and for the
  activity this gives the process map.
* **Per event:** each event gets a node of its own for its value (also called
  "instance-based"), under its own IRI (`event/<case>/<position>/resource`).
  Activity, resource and timestamp can have directly-follows here too: the
  node of an event points to the node of the next event in the case. Nothing
  adds up, the edges run alongside the trace. Attributes get none in this
  form, as that would be one more edge per event for every column.
* **Case attributes** (columns starting with `case:`, one value per case)
  follow the form of the attributes, but never get directly-follows. For them
  "Per event" means one node per case.
* **Across cases:** the trace and
  every directly-follows chain run from the last event of a case to the first
  event of the case that starts next (in the order of `caseFollows`). The
  trace then has events − 1 edges instead of events − cases.

No building block leaves data out. It only changes the form the data takes in
the graph. The interface shows the chosen combination at once as the graph
schema:

![Graph schema of the preset full on BPI 2012: case, event and the kinds of values with their chains](assets/bauplan.svg)

Each kind of value has its colour, and values chosen as literals are dashed.
What is not in the graph is missing from the drawing and named in a line
below it ("Not in this graph: …"). The figures are those of the loaded log,
and for the chains they are upper bounds (events minus cases).

### What it looks like in Turtle

The three forms on a small example: two events, both done by Ben. The
explanation in the mapping step shows the same (IRIs relative to the base):

```turtle
# Literal
<event/1/0> elkg:resourceValue "Ben"^^xsd:string .
<event/1/1> elkg:resourceValue "Ben"^^xsd:string .

# Per value: one node for both events
<event/1/0> elkg:hasResource <resource/Ben> .
<event/1/1> elkg:hasResource <resource/Ben> .
<resource/Ben> a elkg:Resource ;
    rdfs:label "Ben"^^xsd:string .

# Per event: one node for each event
<event/1/0> elkg:hasResource <event/1/0/resource> .
<event/1/0/resource> a elkg:Resource ;
    rdfs:label "Ben"^^xsd:string .
<event/1/1> elkg:hasResource <event/1/1/resource> .
<event/1/1/resource> a elkg:Resource ;
    rdfs:label "Ben"^^xsd:string .
```

An event from BPI 2012, once with `minimal` and once with `standard`:

```turtle
# minimal
<…/event/173697/0> a elkg:Event ;
    elkg:directlyFollows <…/event/173697/1> ;
    elkg:hasActivity <…/activity/A_SUBMITTED> ;
    elkg:hasAttributeValue <…/value/lifecycle_transition/COMPLETE> ;
    elkg:resourceValue "112"^^xsd:string ;
    elkg:timestampValue "2011-10-01T06:11:08.866000+00:00"^^xsd:dateTime .

# standard
<…/event/173697/0> a elkg:Event ;
    elkg:directlyFollows <…/event/173697/1> ;
    elkg:hasActivity <…/activity/A_SUBMITTED> ;
    elkg:hasAttributeValue <…/value/lifecycle_transition/COMPLETE> ;
    elkg:hasCase <…/case/173697> ;
    elkg:hasResource <…/resource/112> ;
    elkg:timestampValue "2011-10-01T06:11:08.866000+00:00"^^xsd:dateTime .
```

The case carries its attributes in the same form:

```turtle
<…/case/173697> a elkg:Case ;
    rdfs:label "173697"^^xsd:string ;
    elkg:caseFollows <…/case/173700> ;
    elkg:contains <…/event/173697/0>, <…/event/173697/1> ;
    elkg:hasAttributeValue <…/value/case_AMOUNT_REQ/15000>, … .

<…/value/case_AMOUNT_REQ/15000> a elkg:AttributeValue ;
    elkg:attributeType <…/attribute/AMOUNT_REQ> ;
    elkg:value 15000 .
```

### How large the presets get

Measured on BPI Challenge 2012 (262,200 events, 13,087 cases):

| Preset | Triples | IRI nodes | Predicates | File (Turtle) |
|---|---:|---:|---:|---:|
| `minimal` | 1,897,990 | 289,040 | 9 | 127 MB |
| `standard` | 2,176,088 | 289,109 | 11 | 147 MB |
| `full` | 2,918,958 | 537,299 | 11 | 222 MB |

The timestamp makes the biggest difference. As nodes, it adds about 248,000
of them, because almost every timestamp occurs only once, and its chain merges
hardly anything. The number of predicates does not depend on the number of
columns, because all attributes share the same three predicates. With "Per
event" (without directly-follows) for activity, resource, timestamp and
attributes at once, the graph has 4,534,242 triples, because then no value
shares a node.

## How the mapping is made

The tool writes the YARRRML mapping from the cleaned log itself. For a log
with five columns that is 100 lines. Each entry describes one kind of node,
for example the values of a column `channel`:

```yaml
  value_channel:
    sources: log
    s: base:value/channel/$(channel)
    po:
    - [a, elkg:AttributeValue]
    - [elkg:attributeType, base:attribute/channel~iri]
    - [elkg:value, $(channel), xsd:string]
```

`s` is the node, `$(...)` is a value from the column, and each line under
`po` is an edge. Because the node is built from the value, all events with
the same value share one node.

RMLMapper works row by row and cannot link one row to the next. For
`directlyFollows` the tool therefore works out beforehand which event comes
next in a case and writes it into the table as a column of its own
(`__next__concept_name` and similar). The chain is then an ordinary entry:

```yaml
  activity_directly_follows:
    sources: log
    s: base:activity/$(concept_name)
    po:
    - [elkg:directlyFollows, base:activity/$(__next__concept_name)~iri]
```

In the same way the table holds the position of each event for "Per event"
(`__seq_of__…`) and, for traces across cases, the successor in the next case
(`__next_across__…`).

Because each row then holds everything it needs, the tool can split a large
log into blocks of whole cases and start RMLMapper once per block. The result
is the same graph. Missing values create no triples.

## Command line

The same steps without the interface, for scripts and repeated runs. From
the `.venv` (on Windows `.venv\Scripts\python`):

```bash
.venv/bin/python -m elkg run data/BPI_Challenge_2012.xes
```

This writes `exports/BPI_Challenge_2012.ttl` with the preset `full`. Unlike
the interface, the command line sets the column roles without asking and
names each guess. `--case`, `--activity`, `--timestamp` and `--resource` set
them yourself, and `--no-resource` leaves the resource empty. If no column is
found for a required role, the error message names the option to use.

**A run from the interface as a command.** The report that the export writes
on request ends with the command that repeats exactly this run, with all its
settings: column roles, answers in the preprocessing, building blocks,
deselected columns, base IRI, output and extra files. Run in the project
folder with the `.venv` active (`source .venv/bin/activate`), it writes the
graph, the CSV and the ontology again, byte for byte (tested in memory mode
and in file mode). If the command line cannot express a setting of the
interface, the report shows no command rather than a wrong one. A command
looks like this:

```bash
python -m elkg run examples/loan_applications.csv \
  --case case_id \
  --activity activity \
  --timestamp timestamp \
  --resource resource \
  --no-drop-duplicates \
  --resource-placeholders-as-missing \
  --variant full \
  --out exports/loan_applications.ttl \
  --report \
  --ontology
```

More examples:

```bash
.venv/bin/python -m elkg inspect data/log.csv           # only load and check, writes nothing
.venv/bin/python -m elkg run log.xes --variant standard --timestamp-level node --out graph.nt
.venv/bin/python -m elkg run log.xes --activity-prefix A_ --lifecycle complete
.venv/bin/python -m elkg run log.xes --activity-pattern '(A_|W_).*'   # activities by a regular expression
.venv/bin/python -m elkg run log.xes --short-iris               # case:1001 and @base in the Turtle file
.venv/bin/python -m elkg run log.xes --dry-run          # only estimate the size of the graph
.venv/bin/python -m elkg run log.xes --log-csv --report --ontology
.venv/bin/python -m elkg run log.xes --resource-level event --timestamp-level event  # a node for each event
.venv/bin/python -m elkg run log.xes --activity-level event_chain  # the same with directly-follows
.venv/bin/python -m elkg run log.xes --chains-across-cases      # traces across cases
.venv/bin/python -m elkg run log.csv --drop-column note --separator semicolon
.venv/bin/python -m elkg run log.csv --merge-case-variant "Send offer"   # merge the spellings of one activity
.venv/bin/python -m elkg run big_log.xes --stream --out graph.nt.gz   # large logs, see below
.venv/bin/python -m elkg run log.xes --block-size 500000          # smaller RMLMapper blocks
```

`python -m elkg run --help` lists all options. A run in which two files would
be the same file (the log and the CSV, or the graph and `vocab.ttl`) stops
before the preprocessing, with exit code 1.

## Python API

```python
from elkg.preprocessing import preprocess, PreprocessingConfig, ColumnMapping
from elkg.mapping import GraphOptions, generate_default_mapping, map_log, dump_yarrrml
from elkg.export import export_graph, export_streamed

# XES: the columns already have the standard names
prep = preprocess("data/BPI_Challenge_2012.xes")

# CSV: assign the columns
prep = preprocess("data/mylog.csv", PreprocessingConfig(
    mapping=ColumnMapping(case="case_id", activity="activity", timestamp="timestamp"),
))

options = GraphOptions.preset("standard").override(timestamp="node")
mapping = generate_default_mapping(prep.df, options=options)
print(dump_yarrrml(mapping))                  # the generated YARRRML

result = map_log(prep.df, mapping)            # RMLMapper → rdflib.Graph
export_graph(result, "graph.ttl")

# a large log: straight into a file, never as a graph in memory
export_streamed(prep.df, mapping, "graph.nt.gz")
```

## Large logs: straight into a file

By default the tool reads all triples into one graph in memory (rdflib) and
then writes it as Turtle. That takes about 1.3 to 1.6 KB per triple. Larger
logs have the **file mode** (interface: "Where the graph goes → Straight into
a file", command line: `--stream`):

- Up to RMLMapper everything is the same: the same table, the same YARRRML,
  the same blocks.
- Then the tool reads each block on its own, writes its triples as N-Triples
  lines (with the same function as the N-Triples export) and sorts them. At
  the end it merges all blocks into one file, each line once. The whole graph
  is never in memory.
- The file holds exactly the same triples as the default way. A graph is a
  set of triples, and the file is, line for line, the sorted N-Triples export
  of the default way (checked with `cmp` on four logs, four block sizes and
  three runs each).
- The output is N-Triples, which is also valid Turtle, only without
  abbreviations, and therefore about twice as large. With the ending `.nt.gz`
  (command line) or the checkbox "Compress with gzip (.nt.gz)" (interface)
  the file is compressed while it is written, to 7 to 9% of the Turtle file.
- The run needs disk space for the file and for its sorted parts. The tool
  warns before the run when the disk does not have it, and the command line
  also names how much it needs. If a run is killed, the next file-mode run removes the parts it left in
  the temporary folder (on Windows once they are a day old).

`--block-size N` (triple attempts per RMLMapper run, default 1,000,000)
applies to both ways. Smaller blocks need less Java memory and take longer.
Much larger ones do not fit in Java's default memory. If a block does not fit,
the tool halves it and keeps the smaller size for the rest of the run, which
costs time. For very wide logs, `--block-size 250000` saves that time.

## Limits

Measured on a computer with 8 GB of memory, with the preset `full`. The times
are for mapping and file, without reading the log. "Python" is the peak
memory of the tool, and RMLMapper needs about 2.3 GB per block next to it.
What matters is not the number of events but events times columns.

| Log | Triples | Default (graph in memory) | File mode |
|---|---:|---|---|
| BPI 2012 | 2.9 M | 221 s, Python 4.3 GB, Turtle 222 MB | 116 s, Python 0.6 GB, 446 MB (`.nt.gz` 19 MB) |
| BPI 2019, 55,000 cases | 4.5 M | runs, Python 5.8 GB | Python 1.5 GB |
| BPI 2019, 110,000 cases | 8.8 M | does not fit (over 8 GB) | Python 2.8 GB |
| BPI 2019 | 19.5 M | does not fit | 29 min, Python 6.2 GB, 3.0 GB (`.nt.gz` 96 MB) |
| BPI 2017 | 22.4 M | does not fit | 27 min, Python 3.5 GB, 3.7 GB (`.nt.gz` 153 MB) |

With 16 GB of memory, the default way also manages the 110,000 cases of
BPI 2019 (Python 11.7 GB), but not the full log.

In file mode the memory no longer depends on the graph but on reading the
log: for the full BPI 2019, pm4py needs 6.2 GB. Every BPI Challenge log has
been mapped in full this way. The two widest, BPI 2020 PermitLog and BPI 2011
Hospital (about 866 and 647 triple attempts per event, against 35 for
BPI 2012), took 45 and 71 minutes. The three largest took hours:

| Log | Events | Triples | Run | `.nt.gz` | Python peak |
|---|---:|---:|---:|---:|---:|
| BPI 2016 Clicks Logged In | 7.2 M | 133.8 M | 3.7 h | 680 MB | 14.4 GB |
| BPI 2016 Clicks NOT Logged In | 9.3 M | 128.0 M | 2.9 h | 758 MB | 11.8 GB |
| BPI 2018 | 2.5 M | 74.2 M | 8.1 h | 602 MB | 23.9 GB |

Their peak lies far above the 8 GB of the computer. It comes from the
preprocessing, which holds the whole table in memory, and macOS kept the runs
going by compressing memory and swapping to disk. On a machine that cannot
swap, such as a container with a fixed memory limit, these logs need that
much memory. The filters in the preprocessing, fewer attribute columns and a
leaner preset make such graphs smaller and faster.

## Test data

Logs go into `data/` (the folder is not under version control). The interface
lists everything there, also in subfolders. To try the tool at once,
`examples/loan_applications.csv` is a small made-up log in the repository
(127 events in 20 cases). A good first real log is BPI
Challenge 2012 in XES from the
[4TU Process Mining Data Library](https://data.4tu.nl/).

## Code layout

An overview of the folders and files. How they work together, and what to
watch out for when changing them, is in [ARCHITECTURE.md](ARCHITECTURE.md).

| Folder | Task |
|---|---|
| `elkg/preprocessing` | load the log, assign the columns, read timestamps, clean, figures |
| `elkg/mapping` | generate YARRRML, run it with yarrrml-parser and RMLMapper, preview |
| `elkg/export` | write files, report, drawings for the interface |
| `elkg/gui` | the Streamlit interface (`state.py` the flow of the steps, `logic.py` the parts without Streamlit, `steps/` one module per step) |

**`elkg/preprocessing`**

| | |
|---|---|
| `loader.py` | reads XES, CSV or ZIP, finds separator and encoding, keeps numbers as the file writes them |
| `schema.py` | column roles, data types, timestamps and time zones |
| `cleaning.py` | empty and missing values, duplicates, filters, sorting |
| `quality.py` | figures per column, the basis of the warnings |
| `pipeline.py` | runs the steps and writes the log of actions and the warnings |

**`elkg/mapping`**

| | |
|---|---|
| `yarrrml.py` | writes the YARRRML mapping |
| `options.py` | building blocks and presets |
| `table.py` | the table for RMLMapper, with the successors worked out beforehand |
| `rml.py` | runs yarrrml-parser and RMLMapper block by block and reads the result |
| `tools.py` | finds and installs RMLMapper, yarrrml-parser and Graphviz, draws the preview |
| `preview.py` | the preview of typical cases |
| `vocabulary.py` + `vocab.ttl` | the vocabulary (ontology) |
| `model.py` | the error type and the check of the base IRI |
| `estimate.py` | estimate of graph size, memory and disk space, memory of the computer |
| `stream.py` | file mode: sort the blocks and merge them into one N-Triples file |
| `provenance.py` | provenance in the graph (optional) |

**`elkg/export`**

| | |
|---|---|
| `model.py` | export settings, results and formats |
| `pipeline.py` | decides target and format |
| `targets.py` | writes Turtle, N-Triples and CSV |
| `report.py` | report, Turtle excerpt, graph schema, case preview, check against the log |

Besides these: `app.py` (starts the interface), `elkg/cli.py` (command line,
also builds the command the report ends with), `elkg/text.py` (numbers and
words of the messages), `elkg/launcher.py` (setup behind the start scripts)
and `elkg/environment.py` (comparison with the tested package versions).

## Development and tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt      # pulls in requirements.txt
python -m elkg setup                     # RMLMapper 8.1.0, yarrrml-parser 1.12.2, Graphviz
streamlit run app.py                     # interface
pytest -q                                # tests
```

The tests only need small synthetic data. Tests that really run RMLMapper are
skipped when the tools are missing. Existing installations can be named with
`ELKG_RMLMAPPER_JAR` and `ELKG_YARRRML_PARSER`, and more Java memory with
`ELKG_JAVA_OPTS=-Xmx4g`. Conventions, test fixtures and how to add a check, a
building block or an option are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Third-party components

The fonts in `static/fonts/` are IBM Plex Sans and IBM Plex Mono under the
SIL Open Font License; the licence texts lie next to them. RMLMapper,
yarrrml-parser and `@hpcc-js/wasm-graphviz` are not part of this repository:
`python -m elkg setup` downloads them into `tools/` under their own licences.
