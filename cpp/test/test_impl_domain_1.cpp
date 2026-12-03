// --------------------------------------------------------------------------
//
// Copyright (C) 2025-present by Pablo Antolin
//
// This file is part of the QUGaR library.
//
// SPDX-License-Identifier:    MIT
//
// --------------------------------------------------------------------------

//! @file test_impl_domain_1.cpp
//! @author Pablo Antolin (pablo.antolin@epfl.ch)
//! @brief Test 1 for unfitted implicit domains: cylinders on grids that are not [0,1]^3.
//! @date 2026-12-03
//!
//! @copyright Copyright (c) 2025-present

#include <catch2/catch_test_macros.hpp>

#include <qugar/bbox.hpp>
#include <qugar/cart_grid_tp.hpp>
#include <qugar/impl_unfitted_domain.hpp>
#include <qugar/point.hpp>
#include <qugar/primitive_funcs_lib.hpp>
#include <qugar/types.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace {

using namespace qugar;
using namespace qugar::impl;

constexpr std::size_t n_cells_dir{ 8 };

//! Cut and full cell ids of a z-aligned cylinder of radius L/4 whose axis goes through
//! (L/2, L/2), on a grid of [0,L]^3 with n_cells_dir^3 cells. The geometry is the same
//! for every L up to a scaling, so the cell ids must not depend on L.
struct CellIds
{
  std::vector<std::int64_t> cut;
  std::vector<std::int64_t> full;
};

template<typename Func> CellIds classify_scaled_cylinder(const real length)
{
  const real radius = length / real{ 4 };
  const Point<3> origin{ length / real{ 2 }, length / real{ 2 }, real{ 0 } };
  const auto cylinder = std::make_shared<Func>(radius, origin);

  const BoundBox<3> domain(real{ 0 }, length);
  const auto grid =
    std::make_shared<CartGridTP<3>>(domain, std::array<std::size_t, 3>({ { n_cells_dir, n_cells_dir, n_cells_dir } }));

  const UnfittedImplDomain<3> unf_domain(cylinder, grid);

  CellIds ids;
  unf_domain.get_cut_cells(ids.cut);
  unf_domain.get_full_cells(ids.full);
  return ids;
}

}// namespace

// NOLINTNEXTLINE(misc-use-anonymous-namespace,readability-function-cognitive-complexity)
TEST_CASE("Bezier cylinder is classified on a grid outside the unit cube", "[impl]")
{
  // The Bezier representation lives in [0,1]^3. Cells are classified on the Bezier restricted
  // to each cell, so a grid of [0,4]^3 must give the same cells as the scaled grid of [0,1]^3,
  // even though the level set has a single sign over [0,1]^3 in the [0,4]^3 case.
  const auto unit = classify_scaled_cylinder<funcs::CylinderBzr>(real{ 1 });
  const auto large = classify_scaled_cylinder<funcs::CylinderBzr>(real{ 4 });

  REQUIRE(!unit.cut.empty());
  REQUIRE(large.cut == unit.cut);
  REQUIRE(large.full == unit.full);
}

// NOLINTNEXTLINE(misc-use-anonymous-namespace,readability-function-cognitive-complexity)
TEST_CASE("General cylinder does not depend on the axial coordinate", "[impl]")
{
  // On the surface of a z-aligned cylinder phi is exactly zero for every z. Evaluating it as
  // |d|^2 - (d.a)^2 - r^2 leaves rounding noise that changes sign along z, which makes the
  // root finding along z find spurious roots.
  const real radius{ 0.25 };
  const funcs::Cylinder cylinder(radius, Point<3>{ 0.5, 0.5, 0.0 });

  constexpr int n_pts{ 2001 };
  for (int i = 0; i < n_pts; ++i) {
    const real z = static_cast<real>(i) / static_cast<real>(n_pts - 1);
    REQUIRE(cylinder(Point<3>{ 0.75, 0.5, z }) == real{ 0 });
    REQUIRE(cylinder.grad(Point<3>{ 0.75, 0.5, z })(2) == real{ 0 });
  }
}

// NOLINTNEXTLINE(misc-use-anonymous-namespace,readability-function-cognitive-complexity)
TEST_CASE("General and Bezier cylinders give the same cells on a grid scaled by 4", "[impl]")
{
  const auto bezier = classify_scaled_cylinder<funcs::CylinderBzr>(real{ 4 });
  const auto general = classify_scaled_cylinder<funcs::Cylinder>(real{ 4 });

  REQUIRE(!general.cut.empty());
  REQUIRE(general.cut == bezier.cut);
  REQUIRE(general.full == bezier.full);
}

// NOLINTNEXTLINE(misc-use-anonymous-namespace,readability-function-cognitive-complexity)
TEST_CASE("General cylinder Hessian is 2 (I - a a^T)", "[impl]")
{
  // Storage order of the symmetric Hessian: (0,0), (0,1), (0,2), (1,1), (1,2), (2,2).
  const funcs::Cylinder cylinder(real{ 0.25 }, Point<3>{ 0.5, 0.5, 0.0 });
  const auto hess = cylinder.hessian(Point<3>{ 0.3, 0.7, 0.2 });

  const std::array<real, 6> expected{ { 2.0, 0.0, 0.0, 2.0, 0.0, 0.0 } };
  for (int ij = 0; ij < 6; ++ij) {
    REQUIRE(hess(ij) == expected.at(static_cast<std::size_t>(ij)));
  }
}
