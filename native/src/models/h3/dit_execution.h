#pragma once

#include "models/h3/dit.h"

namespace tela::model::detail {

template<class Project, class RunBlock, class Normalize>
void run_refiner(const Weights& w, Project project, RunBlock run_block, Normalize normalize) {
  project(w.condition, w.formats.condition);
  for (int i = 0; i < refiner_block_count; ++i)
    run_block(w.refiner[i], w.formats.refiner[i]);
  normalize(w.refiner_norm);
}

}
