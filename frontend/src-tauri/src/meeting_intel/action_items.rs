//! Action items pulled out of a meeting summary's Markdown: the list or table under a heading
//! such as "Action items" / "Next steps", each split into task, owner and due date.

use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ParsedItem {
    pub text: String,
    pub owner: Option<String>,
    pub due: Option<String>,
    pub done: bool,
}

fn is_action_heading(title: &str) -> bool {
    let t = title.to_lowercase();
    ["action item", "action points", "next step", "to-do", "todo", "follow-up", "follow up", "tasks", "assignments", "deliverable"]
        .iter()
        .any(|k| t.contains(k))
}

/// Heading text if the line is a heading: `# Title`, `**Title**`, `**Title:**` or `Title:` alone.
fn heading_text(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if let Some(rest) = trimmed.strip_prefix('#') {
        return Some(rest.trim_start_matches('#').trim().to_string());
    }
    let unbold = trimmed.strip_prefix("**").and_then(|s| s.strip_suffix("**")).or_else(|| trimmed.strip_prefix("**").and_then(|s| s.strip_suffix("**:")));
    if let Some(inner) = unbold {
        if !inner.contains("**") && inner.len() < 80 {
            return Some(inner.trim_end_matches(':').trim().to_string());
        }
    }
    None
}

/// Remove Markdown emphasis and code marks.
pub fn plain(text: &str) -> String {
    let mut out = text.replace("**", "").replace("__", "").replace('`', "");
    // Single-star / underscore emphasis around words: drop the markers only when paired.
    if out.matches('*').count() % 2 == 0 {
        out = out.replace('*', "");
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// List item content and its indentation, if the line is a list item.
fn list_item(line: &str) -> Option<(usize, &str)> {
    let indent = line.len() - line.trim_start().len();
    let t = line.trim_start();
    for marker in ["- ", "* ", "+ ", "• "] {
        if let Some(rest) = t.strip_prefix(marker) {
            return Some((indent, rest.trim()));
        }
    }
    let digits = t.chars().take_while(|c| c.is_ascii_digit()).count();
    if digits > 0 && digits < 4 {
        let rest = &t[digits..];
        if let Some(rest) = rest.strip_prefix(". ").or_else(|| rest.strip_prefix(") ")) {
            return Some((indent, rest.trim()));
        }
    }
    None
}

const DUE_WORDS: &[&str] = &["by ", "before ", "due ", "deadline: ", "deadline ", "until "];

/// "… by Thursday", "(due Friday noon)", "deadline: 21st" -> the date phrase.
fn split_due(task: &str) -> (String, Option<String>) {
    let lower = task.to_lowercase();
    for word in DUE_WORDS {
        if let Some(pos) = lower.rfind(word) {
            // Only at a word boundary.
            if pos > 0 && !lower[..pos].ends_with([' ', '(', ',', '-']) {
                continue;
            }
            let after = &task[pos + word.len()..];
            let phrase: String = after.split(|c| c == '.' || c == ';' || c == ')' || c == ',').next().unwrap_or("").trim().to_string();
            let words = phrase.split_whitespace().count();
            if phrase.is_empty() || words > 5 {
                continue;
            }
            let head = task[..pos].trim_end_matches(|c: char| c == '(' || c == ',' || c == '-' || c.is_whitespace());
            // Keep the rest of the sentence after the date phrase ("… by Friday and hire …").
            let rest = after[phrase.len().min(after.len())..].trim_start_matches(|c: char| c == ')' || c == '.' || c == ';').trim();
            let text = if rest.is_empty() { head.to_string() } else { format!("{} {}", head, rest) };
            return (text.trim().to_string(), Some(phrase));
        }
    }
    (task.to_string(), None)
}

/// Owner names are short and start with a capital letter (or are "Speaker 2", "Team X", ...).
fn looks_like_owner(candidate: &str) -> bool {
    let c = candidate.trim();
    let words = c.split_whitespace().count();
    (1..=4).contains(&words)
        && c.chars().next().is_some_and(|ch| ch.is_uppercase())
        && !c.contains(['.', '?', '!', '(', ')', '[', ']'])
        && !["task", "action", "owner", "note", "decision", "summary"].contains(&c.to_lowercase().as_str())
}

/// Split "Owner: task", "Owner - task", "Owner, Task: ...", "Owner: X, Task: Y" into parts.
fn split_owner(item: &str) -> (Option<String>, String) {
    let lower = item.to_lowercase();
    if let (Some(o), Some(t)) = (lower.find("owner:"), lower.find("task:")) {
        let (owner, task) = if o < t {
            (item[o + 6..t].trim().trim_end_matches(',').trim(), item[t + 5..].trim())
        } else {
            (item[o + 6..].trim(), item[t + 5..o].trim().trim_end_matches(',').trim())
        };
        return (Some(owner.to_string()).filter(|s| !s.is_empty()), task.to_string());
    }
    for sep in [": ", " – ", " — ", " - "] {
        if let Some(pos) = item.find(sep) {
            let (owner, task) = (&item[..pos], &item[pos + sep.len()..]);
            if looks_like_owner(owner) && !task.trim().is_empty() {
                return (Some(owner.trim().to_string()), task.trim().to_string());
            }
        }
    }
    (None, item.to_string())
}

/// `text` without a leading case-insensitive label such as "Task:".
fn strip_label<'a>(text: &'a str, labels: &[&str]) -> Option<&'a str> {
    let lower = text.to_lowercase();
    labels
        .iter()
        .find(|l| lower.starts_with(*l))
        .and_then(|l| text.get(l.len()..))
        .map(str::trim)
        .filter(|rest| !rest.is_empty())
}

/// A parent list line that groups the items under it, and the owner it names, if any:
/// "**Owner: Marco**", "**Marco**" (a bare name) or "**Mobile release**:" (no owner).
fn group_label(content: &str) -> Option<Option<String>> {
    let label = plain(content);
    let with_colon = label.ends_with(':');
    let label = label.trim_end_matches(':').trim();
    if let Some(name) = strip_label(label, &["owner:", "owners:", "assignee:", "responsible:"]) {
        return Some(Some(name.to_string()));
    }
    if with_colon {
        return Some(None);
    }
    looks_like_owner(label).then(|| Some(label.to_string()))
}

fn parse_item(raw: &str) -> Option<ParsedItem> {
    let mut text = raw.trim().to_string();
    let mut done = false;
    for (prefix, checked) in [("[ ] ", false), ("[x] ", true), ("[X] ", true)] {
        if let Some(rest) = text.strip_prefix(prefix) {
            text = rest.to_string();
            done = checked;
        }
    }
    let mut text = plain(&text);
    if text.is_empty() || text.to_lowercase().starts_with("none") {
        return None;
    }
    // "Task: Fix the crash" (a label, not an owner) unless it is "Task: X, Owner: Y".
    if !text.to_lowercase().contains("owner:") {
        if let Some(rest) = strip_label(&text, &["task:", "action:", "action item:", "todo:", "to-do:"]) {
            text = rest.to_string();
        }
    }
    let (owner, task) = split_owner(&text);
    let (task, due) = split_due(&task);
    let task = task.trim().trim_end_matches(['.', ',']).trim().to_string();
    if task.is_empty() {
        return None;
    }
    let mut task_chars = task.chars();
    let task = match task_chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + task_chars.as_str(),
        None => task,
    };
    Some(ParsedItem { text: task, owner, due, done })
}

fn split_row(line: &str) -> Vec<String> {
    line.trim().trim_matches('|').split('|').map(|c| plain(c.trim())).collect()
}

/// Rows of a Markdown table under the heading, using the header to find task/owner/due columns.
fn parse_table(lines: &[&str]) -> Vec<ParsedItem> {
    let header = split_row(lines[0]);
    let find = |keys: &[&str]| header.iter().position(|h| keys.iter().any(|k| h.to_lowercase().contains(k)));
    let task_col = find(&["task", "action", "item", "what"]).unwrap_or(0);
    let owner_col = find(&["owner", "assignee", "who", "responsible"]);
    let due_col = find(&["due", "deadline", "date", "when"]);
    let status_col = find(&["status", "done", "state"]);
    lines[1..]
        .iter()
        .filter(|l| !l.replace(['|', '-', ':', ' '], "").is_empty())
        .filter_map(|line| {
            let cells = split_row(line);
            let text = cells.get(task_col)?.trim().to_string();
            if text.is_empty() {
                return None;
            }
            let cell = |col: Option<usize>| col.and_then(|c| cells.get(c)).map(|s| s.trim().to_string()).filter(|s| !s.is_empty() && s != "-");
            let done = cell(status_col).is_some_and(|s| {
                let s = s.to_lowercase();
                s.contains("done") || s.contains("complete") || s.contains("closed") || s == "x" || s == "✓"
            });
            Some(ParsedItem { text, owner: cell(owner_col), due: cell(due_col), done })
        })
        .collect()
}

/// Extract action items from summary Markdown. Empty when the summary has no such section.
pub fn extract(markdown: &str) -> Vec<ParsedItem> {
    let lines: Vec<&str> = markdown.lines().collect();
    let mut items = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let Some(title) = heading_text(lines[i]) else {
            i += 1;
            continue;
        };
        if !is_action_heading(&title) {
            i += 1;
            continue;
        }
        // Section body: until the next heading of any kind.
        let start = i + 1;
        let mut end = start;
        while end < lines.len() && heading_text(lines[end]).is_none() {
            end += 1;
        }
        let body: Vec<&str> = lines[start..end].iter().copied().filter(|l| !l.trim().is_empty()).collect();
        // A table anywhere in the section (Meetily's templates ask for tables, sometimes after
        // an introductory sentence); otherwise the section's list items.
        let table_start = body.iter().position(|l| l.trim_start().starts_with('|'));
        if let Some(t) = table_start {
            let table: Vec<&str> = body[t..].iter().copied().take_while(|l| l.trim_start().starts_with('|')).collect();
            if table.len() > 1 {
                items.extend(parse_table(&table));
            }
        } else {
            let entries: Vec<(usize, &str)> = body.iter().filter_map(|l| list_item(l)).collect();
            // Owners named by enclosing group lines, innermost last.
            let mut owners: Vec<(usize, String)> = Vec::new();
            for (k, (indent, content)) in entries.iter().enumerate() {
                while owners.last().is_some_and(|(level, _)| level >= indent) {
                    owners.pop();
                }
                // A parent with deeper children may be a group label rather than a task.
                let has_children = entries.get(k + 1).is_some_and(|(next, _)| next > indent);
                if has_children {
                    if let Some(owner) = group_label(content) {
                        if let Some(owner) = owner {
                            owners.push((*indent, owner));
                        }
                        continue;
                    }
                }
                if let Some(mut item) = parse_item(content) {
                    if item.owner.is_none() {
                        item.owner = owners.last().map(|(_, owner)| owner.clone());
                    }
                    if !items.iter().any(|existing: &ParsedItem| existing.text == item.text && existing.owner == item.owner) {
                        items.push(item);
                    }
                }
            }
        }
        i = end.max(i + 1);
    }
    items
}

/// The Markdown section under the first heading matching one of `keys` (for the follow-up email).
pub fn section(markdown: &str, keys: &[&str]) -> Option<String> {
    let lines: Vec<&str> = markdown.lines().collect();
    let start = lines.iter().position(|l| heading_text(l).is_some_and(|t| keys.iter().any(|k| t.to_lowercase().contains(k))))?;
    let body: Vec<&str> = lines[start + 1..].iter().copied().take_while(|l| heading_text(l).is_none()).collect();
    let text = body.join("\n").trim().to_string();
    (!text.is_empty()).then_some(text)
}

/// Plain-text follow-up email for a meeting: recap, decisions and action items.
pub fn follow_up_email(title: &str, date: &str, markdown: &str, items: &[ParsedItem]) -> String {
    let to_plain = |md: String| {
        md.lines()
            .map(|l| match list_item(l) {
                Some((indent, content)) => format!("{}- {}", " ".repeat(indent), plain(content)),
                None => plain(l),
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let mut email = format!("Subject: Follow-up: {}\n\nHi all,\n\nThanks for joining {} on {}. Here is a quick recap.\n", title, title, date);
    if let Some(summary) = section(markdown, &["summary", "overview", "recap", "key points", "highlights"]) {
        email.push_str(&format!("\nSummary\n{}\n", to_plain(summary)));
    }
    if let Some(decisions) = section(markdown, &["decision"]) {
        email.push_str(&format!("\nDecisions\n{}\n", to_plain(decisions)));
    }
    if !items.is_empty() {
        email.push_str("\nAction items\n");
        for item in items {
            let mut line = String::from("- ");
            if let Some(owner) = &item.owner {
                line.push_str(&format!("{}: ", owner));
            }
            line.push_str(&item.text);
            if let Some(due) = &item.due {
                line.push_str(&format!(" (by {})", due));
            }
            if item.done {
                line.push_str(" [done]");
            }
            email.push_str(&line);
            email.push('\n');
        }
    }
    email.push_str("\nLet me know if I missed anything.\n");
    email
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(text: &str, owner: Option<&str>, due: Option<&str>) -> ParsedItem {
        ParsedItem { text: text.into(), owner: owner.map(Into::into), due: due.map(Into::into), done: false }
    }

    #[test]
    fn bold_owner_and_due() {
        let md = "## Summary\nStuff.\n\n## Action Items\n- **Marco** - Fix upload crash by **Thursday**.\n- **Aisha** - Create login template by **tomorrow** and hire contractor by **Monday**.\n\n## Notes\n- not an item";
        let items = extract(md);
        assert_eq!(items[0], item("Fix upload crash", Some("Marco"), Some("Thursday")));
        assert_eq!(items[1].owner.as_deref(), Some("Aisha"));
        assert_eq!(items[1].due.as_deref(), Some("Monday"));
        assert_eq!(items.len(), 2);
    }

    #[test]
    fn owner_colon_and_owner_task_fields() {
        let md = "# Action items (owner: task)\n- Marco: Fix upload crash by Thursday.\n- Owner: Priya, Task: Tell marketing about the new date.\n";
        let items = extract(md);
        assert_eq!(items[0], item("Fix upload crash", Some("Marco"), Some("Thursday")));
        assert_eq!(items[1], item("Tell marketing about the new date", Some("Priya"), None));
    }

    #[test]
    fn grouped_items_and_checkboxes() {
        let md = "**Action Items**\n- **Mobile Release**:\n  - Marco: Fix DKIM records (today)\n  - [x] Priya: Email Dana\n- Leo: Write-up for all-hands (Friday)\n";
        let items = extract(md);
        assert_eq!(items.len(), 3);
        assert_eq!(items[0].owner.as_deref(), Some("Marco"));
        assert!(items[1].done);
        assert_eq!(items[2].owner.as_deref(), Some("Leo"));
    }

    #[test]
    fn table_rows() {
        let md = "## Next Steps\n| Task | Owner | Due |\n|---|---|---|\n| Roll out variant B | Leo | Wednesday |\n| Hire contractor | Aisha | - |\n";
        let items = extract(md);
        assert_eq!(items[0], item("Roll out variant B", Some("Leo"), Some("Wednesday")));
        assert_eq!(items[1], item("Hire contractor", Some("Aisha"), None));
    }

    #[test]
    fn meetily_template_tables() {
        // standard_meeting.json
        let md = "## Action Items\nHere are the tasks:\n\n| **Owner** | Task | Due | Reference Transcript Segment | Segment Time stamp |\n| --- | --- | --- | --- | --- |\n| **Marco** | Fix the upload crash | Thursday | \"I can switch us to the streaming decoder\" | 01:12 |\n";
        assert_eq!(extract(md), vec![item("Fix the upload crash", Some("Marco"), Some("Thursday"))]);
        // project_sync.json, with a status column
        let md = "# Action Items\n| **Owner** | **Task** | **Due Date** | **Priority** | **Status** |\n| --- | --- | --- | --- | --- |\n| Leo | Roll out variant B | Wednesday | High | Done |\n| Aisha | Hire contractor | Monday | Medium | Open |\n";
        let items = extract(md);
        assert!(items[0].done && !items[1].done);
        assert_eq!(items[1].due.as_deref(), Some("Monday"));
    }

    #[test]
    fn owner_groups_with_task_labels() {
        // Qwen3 1.7B on the Snapdragon NPU, verbatim layout.
        let md = "## **Action Items**  \n- **Owner: Marco**  \n  - **Task**: Fix upload crash (deadline: Thursday end).  \n  - **Task**: Fix DKIM (deadline: today).  \n- **Owner: Priya**  \n  - **Task**: Email Dana about new release date (deadline: today).  \n";
        let items = extract(md);
        assert_eq!(items.len(), 3, "{:?}", items);
        assert_eq!(items[0].owner.as_deref(), Some("Marco"));
        assert!(items[0].text.starts_with("Fix upload crash"), "{:?}", items[0]);
        assert_eq!(items[2].owner.as_deref(), Some("Priya"));
        assert!(items[2].text.starts_with("Email Dana"), "{:?}", items[2]);
    }

    #[test]
    fn no_section_no_items() {
        assert!(extract("## Summary\n- We talked.\n").is_empty());
    }

    #[test]
    fn email_has_recap_and_items() {
        let md = "## Summary\n- Release moved to the 21st.\n## Key decisions\n- Roll out variant B.\n## Action items\n- Leo: Roll out variant B by Wednesday\n";
        let items = extract(md);
        let email = follow_up_email("Product sync", "1 Dec 2026", md, &items);
        assert!(email.contains("Release moved to the 21st"));
        assert!(email.contains("Roll out variant B."));
        assert!(email.contains("- Leo: Roll out variant B (by Wednesday)"));
    }
}
