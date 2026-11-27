// the Node test runner (milestone 0): the process's environment as the program's, so RECOMP_* switch it as natively
Module.preRun = (Module.preRun || []).concat(() => { if (typeof process !== 'undefined') for (const k in process.env) ENV[k] = process.env[k]; });
