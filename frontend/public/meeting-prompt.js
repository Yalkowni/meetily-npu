// The meeting prompt (src-tauri/src/meeting_detect/prompt.rs). The app name and whether screen
// recording is offered come in the URL; buttons call back into Rust.
(function () {
  var params = new URLSearchParams(window.location.search);
  var appName = params.get('app') || 'Meeting';
  document.getElementById('title').textContent = /call|huddle/i.test(appName) ? appName + ' detected' : appName + ' call detected';
  document.getElementById('record-screen').hidden = params.get('screen') !== '1';

  var answered = false;
  function respond(action) {
    if (answered) return;
    answered = true;
    window.__TAURI_INTERNALS__.invoke('meeting_prompt_respond', { action: action });
  }

  document.querySelectorAll('button[data-action]').forEach(function (button) {
    button.addEventListener('click', function () { respond(button.getAttribute('data-action')); });
  });

  // Unanswered prompts go away after a minute (counts as "Not now").
  setTimeout(function () { respond('dismiss'); }, 60000);
})();
