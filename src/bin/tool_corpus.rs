//! Generate tool-calling SFT data for DeepSeek-format models.
//!
//! Ported from `scripts/tool_corpus.py`. Records are
//! `{"messages": [...], "tools": [...]}`. Assistant tool calls carry
//! `arguments` as a JSON string.

use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde_json::{json, Value};

const SYSTEM: &str = "You are opencode, an AI coding agent. Use the provided tools to inspect and modify the workspace. Call a tool when it is needed and answer directly when it is not.";

const TOOLS_JSON: &str = r##"[
  {
    "type": "function",
    "function": {
      "name": "bash",
      "description": "Run a shell command in the workspace and return its output.",
      "parameters": {
        "type": "object",
        "properties": {
          "command": { "type": "string", "description": "Command to execute" },
          "description": { "type": "string", "description": "Short description" },
          "timeout": { "type": "integer", "description": "Timeout in milliseconds" }
        },
        "required": ["command"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "read",
      "description": "Read a file from the workspace.",
      "parameters": {
        "type": "object",
        "properties": {
          "filePath": { "type": "string" },
          "offset": { "type": "integer" },
          "limit": { "type": "integer" }
        },
        "required": ["filePath"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "write",
      "description": "Write a file.",
      "parameters": {
        "type": "object",
        "properties": { "filePath": { "type": "string" }, "content": { "type": "string" } },
        "required": ["filePath", "content"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "edit",
      "description": "Edit a file by exact string replacement.",
      "parameters": {
        "type": "object",
        "properties": {
          "filePath": { "type": "string" },
          "oldString": { "type": "string" },
          "newString": { "type": "string" }
        },
        "required": ["filePath", "oldString", "newString"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "glob",
      "description": "Find files matching a glob pattern.",
      "parameters": {
        "type": "object",
        "properties": { "pattern": { "type": "string" }, "path": { "type": "string" } },
        "required": ["pattern"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "grep",
      "description": "Search file contents with a regular expression.",
      "parameters": {
        "type": "object",
        "properties": {
          "pattern": { "type": "string" },
          "path": { "type": "string" },
          "include": { "type": "string" }
        },
        "required": ["pattern"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "webfetch",
      "description": "Fetch a URL and return it as text or markdown.",
      "parameters": {
        "type": "object",
        "properties": { "url": { "type": "string" }, "format": { "type": "string", "enum": ["text", "markdown", "html"] } },
        "required": ["url"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "todowrite",
      "description": "Replace the session todo list.",
      "parameters": {
        "type": "object",
        "properties": {
          "todos": {
            "type": "array",
            "items": {
              "type": "object",
              "properties": {
                "content": { "type": "string" },
                "status": { "type": "string", "enum": ["pending", "in_progress", "completed"] },
                "priority": { "type": "string", "enum": ["low", "medium", "high"] }
              },
              "required": ["content", "status", "priority"]
            }
          }
        },
        "required": ["todos"]
      }
    }
  }
]"##;

const FILES: &[&str] = &[
    "src/app.py",
    "src/hmcli/cli.py",
    "src/hmcli/train.py",
    "scripts/build.sh",
    "tests/test_api.py",
    "lib/parser.go",
];
const DIRS: &[&str] = &["src", "tests", "scripts", "lib", "docs"];

fn call(name: &str, arguments: Value) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": name,
            "arguments": serde_json::to_string(&arguments).unwrap_or_else(|_| "{}".into()),
        },
    })
}

fn tool(name: &str, content: &str) -> Value {
    json!({ "role": "tool", "name": name, "content": content })
}

fn assistant_calls(calls: Vec<Value>) -> Value {
    json!({ "role": "assistant", "content": Value::Null, "tool_calls": calls })
}

fn assistant(content: &str) -> Value {
    json!({ "role": "assistant", "content": content })
}

fn conversation(user: &str, turns: Vec<Value>, tools: &Value) -> Value {
    let mut messages = vec![
        json!({ "role": "system", "content": SYSTEM }),
        json!({ "role": "user", "content": user }),
    ];
    messages.extend(turns);
    json!({ "messages": messages, "tools": tools, "source": "tool-corpus" })
}

fn scenario(index: usize, tools: &Value) -> Value {
    let path = FILES[index % FILES.len()];
    let directory = DIRS[index % DIRS.len()];
    match index % 15 {
        0 => conversation(
            "List the files in the repository root.",
            vec![
                assistant_calls(vec![call("bash", json!({"command":"ls -la","description":"List repository root"}))]),
                tool("bash", "total 24\ndrwxr-xr-x 1 dev dev 4096 .\n-rw-r--r-- 1 dev dev 512 README.md\ndrwxr-xr-x 1 dev dev 4096 src\ndrwxr-xr-x 1 dev dev 4096 tests"),
                assistant("The root contains `README.md`, `src/`, and `tests/`."),
            ],
            tools,
        ),
        1 => conversation(
            &format!("Find every Python file under {}.", directory),
            vec![
                assistant_calls(vec![call("glob", json!({"pattern":"**/*.py","path":directory}))]),
                tool("glob", &format!("{0}/app.py\n{0}/utils.py\n{0}/models/loader.py", directory)),
                assistant(&format!("Found 3 Python files under `{0}`: `app.py`, `utils.py`, and `models/loader.py`.", directory)),
            ],
            tools,
        ),
        2 => conversation(
            &format!("Show me the first 40 lines of {}.", path),
            vec![
                assistant_calls(vec![call("read", json!({"filePath":path,"limit":40}))]),
                tool("read", "1  import json\n2  from pathlib import Path\n3\n4  def load(path: Path) -> dict:\n5      return json.loads(path.read_text())\n6\n7  def save(path: Path, data: dict) -> None:\n8      path.write_text(json.dumps(data, indent=2))"),
                assistant(&format!("`{}` defines `load()` and `save()` helpers around JSON files.", path)),
            ],
            tools,
        ),
        3 => conversation(
            "Where is the training entry point defined?",
            vec![
                assistant_calls(vec![call("grep", json!({"pattern":"def train\\(","include":"*.py"}))]),
                tool("grep", "src/hmcli/train.py:448:def train(options: TrainingOptions, *, dry_run: bool = False) -> dict[str, Any]:"),
                assistant("It is defined in `src/hmcli/train.py` at line 448."),
            ],
            tools,
        ),
        4 => conversation(
            &format!("In {}, rename `load` to `load_json` everywhere.", path),
            vec![
                assistant_calls(vec![call("read", json!({"filePath":path}))]),
                tool("read", "import json\n\ndef load(path):\n    return json.loads(path.read_text())\n"),
                assistant_calls(vec![call("edit", json!({"filePath":path,"oldString":"def load(path):","newString":"def load_json(path):"}))]),
                tool("edit", &format!("Edited {}", path)),
                assistant(&format!("Renamed `load` to `load_json` in `{}`.", path)),
            ],
            tools,
        ),
        5 => {
            let target = format!("{}/healthcheck.py", directory);
            conversation(
                &format!("Create {} with a function that returns True.", target),
                vec![
                    assistant_calls(vec![call("write", json!({"filePath":target,"content":"\"\"\"Health check helpers.\"\"\"\n\n\ndef healthy() -> bool:\n    return True\n"}))]),
                    tool("write", &format!("Wrote {}", target)),
                    assistant(&format!("Created `{}` with a `healthy()` function returning `True`.", target)),
                ],
                tools,
            )
        }
        6 => conversation(
            "Run the test suite and tell me what failed.",
            vec![
                assistant_calls(vec![call("bash", json!({"command":"pytest -q","description":"Run tests"}))]),
                tool("bash", "..F\n1 failed, 2 passed in 0.42s\nFAILED tests/test_api.py::test_health - AssertionError: assert 500 == 200"),
                assistant("Two tests passed and one failed: `tests/test_api.py::test_health` expected HTTP 200 but received 500."),
            ],
            tools,
        ),
        7 => conversation(
            "What changed in the working tree?",
            vec![
                assistant_calls(vec![call("bash", json!({"command":"git status --short","description":"Show changed files"}))]),
                tool("bash", " M src/hmcli/cli.py\n?? scripts/tool_corpus.py"),
                assistant("`src/hmcli/cli.py` is modified and `scripts/tool_corpus.py` is untracked."),
            ],
            tools,
        ),
        8 => conversation(
            "Check the Ollama tool-calling docs and summarize the request format.",
            vec![
                assistant_calls(vec![call("webfetch", json!({"url":"https://docs.ollama.com/capabilities/tool-calling","format":"markdown"}))]),
                tool("webfetch", "Ollama tool calling: pass `tools` as an array of function schemas; tool results are sent back as messages with role `tool` and `tool_name`."),
                assistant("Ollama accepts OpenAI-style `tools` schemas. Tool results go back as `role: tool` messages carrying `tool_name` and the result content."),
            ],
            tools,
        ),
        9 => conversation(
            &format!("Show the TODO comments in {} and the files that contain them.", directory),
            vec![
                assistant_calls(vec![
                    call("grep", json!({"pattern":"TODO","path":directory})),
                    call("glob", json!({"pattern":"**/*.py","path":directory})),
                ]),
                tool("grep", &format!("{0}/app.py:12:# TODO: validate input", directory)),
                tool("glob", &format!("{0}/app.py\n{0}/utils.py", directory)),
                assistant(&format!("`{0}/app.py` has one TODO at line 12 about validating input.", directory)),
            ],
            tools,
        ),
        10 => conversation(
            "Find where `TrainingOptions` is constructed, then show that file.",
            vec![
                assistant_calls(vec![call("grep", json!({"pattern":"TrainingOptions\\(","include":"*.py"}))]),
                tool("grep", "src/hmcli/cli.py:198:    return TrainingOptions(\nsrc/hmcli/cli.py:533:        training = _training_options(args, str(model), train_file, adapter_dir)"),
                assistant_calls(vec![call("read", json!({"filePath":"src/hmcli/cli.py","offset":190,"limit":40}))]),
                tool("read", "198:     return TrainingOptions(\n199:         model=model,\n200:         train_file=data,\n201:         output=output,"),
                assistant("`TrainingOptions` is built in `_training_options()` in `src/hmcli/cli.py`, around line 198."),
            ],
            tools,
        ),
        11 => conversation(
            "Explain the difference between a list and a tuple in Python.",
            vec![assistant("A list is mutable and has a variable length; a tuple is immutable and usually fixed-size. Use a tuple for records that should not change and a list for collections you will modify.")],
            tools,
        ),
        12 => conversation(
            "Add a health endpoint, run the tests, and report the result.",
            vec![
                assistant_calls(vec![call("todowrite", json!({"todos":[{"content":"Add /health endpoint","status":"in_progress","priority":"high"},{"content":"Run the test suite","status":"pending","priority":"high"}]}))]),
                tool("todowrite", "Todo list updated"),
                assistant_calls(vec![call("edit", json!({"filePath":"src/app.py","oldString":"@app.get(\"/\")","newString":"@app.get(\"/health\")\ndef health():\n    return {\"ok\": True}\n\n\n@app.get(\"/\")"}))]),
                tool("edit", "Edited src/app.py"),
                assistant_calls(vec![call("bash", json!({"command":"pytest -q","description":"Run tests"}))]),
                tool("bash", "3 passed in 0.31s"),
                assistant("Added `GET /health` returning `{\"ok\": true}`; all 3 tests pass."),
            ],
            tools,
        ),
        13 => conversation(
            "The build fails with a missing dependency. Diagnose and fix it.",
            vec![
                assistant_calls(vec![call("bash", json!({"command":"python -m build","description":"Build the package"}))]),
                tool("bash", "ModuleNotFoundError: No module named 'setuptools'"),
                assistant_calls(vec![call("bash", json!({"command":"python -m pip install -U setuptools wheel","description":"Install build backend"}))]),
                tool("bash", "Successfully installed setuptools-75.1.0 wheel-0.44.0"),
                assistant_calls(vec![call("bash", json!({"command":"python -m build","description":"Rebuild the package"}))]),
                tool("bash", "Successfully built rabidity-0.1.0.tar.gz and rabidity-0.1.0-py3-none-any.whl"),
                assistant("The build backend was missing. Installed `setuptools` and `wheel`, then rebuilt successfully."),
            ],
            tools,
        ),
        _ => conversation(
            &format!("Open {} and replace every `print(` call with `log.debug(`.", path),
            vec![
                assistant_calls(vec![call("read", json!({"filePath":path}))]),
                tool("read", "print('starting')\nprint('done')\n"),
                assistant_calls(vec![call("edit", json!({"filePath":path,"oldString":"print('starting')","newString":"log.debug('starting')"}))]),
                tool("edit", &format!("Edited {}", path)),
                assistant_calls(vec![call("edit", json!({"filePath":path,"oldString":"print('done')","newString":"log.debug('done')"}))]),
                tool("edit", &format!("Edited {}", path)),
                assistant(&format!("Replaced both `print()` calls in `{}` with `log.debug()`.", path)),
            ],
            tools,
        ),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out_path = std::path::PathBuf::from("data/tool-corpus.jsonl");
    let mut eval_out: Option<std::path::PathBuf> = None;
    let mut count = 400usize;
    let mut holdout = 0.1f64;
    let mut seed = 42u64;
    let mut i = 0;
    while i < args.len() {
        let value = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--out" => { out_path = std::path::PathBuf::from(value); i += 1; }
            "--eval-out" => { eval_out = Some(std::path::PathBuf::from(value)); i += 1; }
            "--count" => { count = value.parse().unwrap_or(400); i += 1; }
            "--holdout" => { holdout = value.parse().unwrap_or(0.1); i += 1; }
            "--seed" => { seed = value.parse().unwrap_or(42); i += 1; }
            _ => {}
        }
        i += 1;
    }
    if count < 1 {
        eprintln!("--count must be >= 1");
        std::process::exit(2);
    }

    let tools: Value = serde_json::from_str(TOOLS_JSON).expect("embedded tools");
    let mut records: Vec<Value> = (0..count).map(|i| scenario(i, &tools)).collect();
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    records.shuffle(&mut rng);
    let cut = if eval_out.is_some() {
        ((records.len() as f64) * (1.0 - holdout)) as usize
    } else {
        records.len()
    };
    let cut = cut.min(records.len());

    if let Some(parent) = out_path.parent() { std::fs::create_dir_all(parent).unwrap(); }
    {
        use std::io::Write;
        let mut out = std::io::BufWriter::new(std::fs::File::create(&out_path).unwrap());
        for record in &records[..cut] { writeln!(out, "{}", serde_json::to_string(record).unwrap()).unwrap(); }
    }
    if let Some(eval_path) = &eval_out {
        use std::io::Write;
        if let Some(parent) = eval_path.parent() { std::fs::create_dir_all(parent).unwrap(); }
        let mut out = std::io::BufWriter::new(std::fs::File::create(eval_path).unwrap());
        for record in &records[cut..] { writeln!(out, "{}", serde_json::to_string(record).unwrap()).unwrap(); }
    }
    println!("{}", serde_json::to_string(&json!({
        "out": out_path.to_string_lossy(),
        "records": cut,
        "eval": records.len() - cut,
    })).unwrap());
}
