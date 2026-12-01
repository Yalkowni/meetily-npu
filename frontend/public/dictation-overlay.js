// Driven from Rust via window.eval (see src-tauri/src/dictation/overlay.rs).
(function () {
  var pill = document.getElementById('pill');
  var label = document.getElementById('label');
  var bar = document.getElementById('bar');
  var LABELS = { listening: 'Listening…', transcribing: 'Transcribing…', error: 'Dictation error' };

  window.setDictationLevel = function (level) {
    // Speech peaks sit around 0.05–0.5; a square-root curve makes quiet speech visible.
    bar.style.width = Math.min(100, Math.sqrt(level) * 140) + '%';
  };

  window.setDictationState = function (state, level, message) {
    pill.className = 'pill ' + state;
    label.textContent = message || LABELS[state] || '';
    window.setDictationLevel(level || 0);
  };
})();
