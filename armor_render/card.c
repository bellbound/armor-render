/* Python that asks for the strong graphics card; card.py builds it. */
#include <Python.h>
#include <windows.h>
__declspec(dllexport) DWORD NvOptimusEnablement = 1;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
int wmain(int argc, wchar_t **argv) { return Py_Main(argc, argv); }
