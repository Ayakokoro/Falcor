#pragma once
#include "CloudGPISLOD.h"

namespace CloudGPISLOD
{
// Fit both calibrated means against identical fine paths. Keep each base kernel fixed.
void fitTransmission(Result& fields, const Options& options);
}
