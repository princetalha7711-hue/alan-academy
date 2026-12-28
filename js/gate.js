// Runs before the app loads: a visitor who is not signed in sees the front page at once.
if (/^(#\/?(home)?)?$/.test(location.hash) && !Object.keys(localStorage).some((k) => /^sb-.+-auth-token$/.test(k))) location.replace('/welcome.html');
