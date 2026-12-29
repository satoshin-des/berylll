# frozen_string_literal: true

require 'matrix'

module Berylll
  class GSO
    # initialize the GSO
    #
    # == Arguments
    # [Basis] The lattice basis matrix to compute GSO-informations
    #
    # == Exception
    # [TypeError] Occurs if the value whose class is not Basis passed
    def initialize(basis)
      unless basis.is_a?(Basis)
        raise TypeError, "expected Basis, got #{basis.class}"
      end
      
      @basis = basis
      @n = @basis.get_basis.row_count
      @m = @basis.get_basis.column_count
      @mu = nil
      @bb = nil
    end
    
    # Computes the GSO-information with MGS-algorithm
    def compute
      @mu = Matrix.identity(@basis.rank).map(&:to_f)
      @b_star = @basis.get_basis.map(&:to_f)
      @bb = Vector.zero(@basis.rank).map(&:to_f)

      inv_bb = Vector.zero(@basis.rank).map(&:to_f)

      for i in 0..(@n - 1) do
        v = @basis[i].map(&:to_f)
        norm_sq_old = v.inner_product(v)
        norm_sq_new = norm_sq_old

        if i > 0
          2.times do
            # MGS algorithm
            for j in 0..(i - 1) do
              if inv_bb[j] == 0
                next
              end
              
              delta = v.inner_product(@b_star.row(j)) * inv_bb[j]
              @mu[i, j] += delta

              v -= delta * @b_star.row(j)
            end

            norm_sq_new = v.inner_product(v)
            if norm_sq_new >= 0.5 * norm_sq_old
              break
            end
            norm_sq_old = norm_sq_new
          end
        else
          norm_sq_new = norm_sq_old
        end

        @b_star[i, 0..-1] = v
        @bb[i] = norm_sq_new
        if @bb[i] > 0
          inv_bb[i] = 1.0 / @bb[i]
        else
          inv_bb[i] = 0.0
        end
      end
    end
    
    # Updates GSO-informations when swaps two basis vectors basis[k - 1] and basis[k]
    #
    # == Arguments
    # [Integer] index
    #
    # == Exception
    # [ArgumentError] Occurs if k or k-1 is out of range
    def gso_update_swap(k)
      unless 1 <= k and k < @n
        raise ArgumentError, "index is out of range"
      end

      nu = @mu[k, k - 1]
      bb = @bb[k] + nu * nu * @bb[k - 1]
      @mu[k, k - 1] = nu * @bb[k - 1] / bb
      @bb[k] *= @bb[k - 1] / bb
      @bb[k - 1] = bb
      
      for j in 0..(k - 2) do
        @mu[k - 1, j], @mu[k, j] = @mu[k, j], @mu[k - 1, j]
      end

      for i in (k + 1)..(@n - 1) do
        t = @mu[i, k]
        @mu[i, k] = @mu[i, k - 1] - nu * t
        @mu[i, k - 1] = t + @mu[k, k - 1] * @mu[i, k]
      end
    end

    def gso_update_axpy(q, j, i)
      for k in 0..j do
        @mu[i, k] += q * @mu[j, k]
      end
    end
    
    # Computes GSA-slope with base
    #
    # == Arguments
    # [Numeric] base of logarithm
    #
    # == Returns
    # [Float] GSA-slope of the basis
    #
    # == Exception
    # [TypeError] Occurs if the value whose class is not Numeric passed
    # [ArgumentError] Occurs if the value that does not satisfy the condition of base of logarithm, Infinity, or NaN passed, or lattice rank is 1
    def slope(bas = Math.E)
      unless bas.is_a?(Numeric)
        raise TypeError, "Numeric expected, got #{bas.class}"
      end

      if bas <= 0 || bas == 1 || bas.infinite? || (bas.is_a?(Float) && bas.nan?)
        raise ArgumentError, "Augument does not satisfy the condition of base of logarithm"
      end

      if @n == 1
        raise ArgumentError, "GSA-slope of 1-dimensional lattice is not defined"
      end

      s = 0.0
      t = 0.0

      for i in 0..(@n - 1) do
        s += (i + 1) * Math.log(@bb[i], bas)
        t += Math.log(@bb[i], bas)
      end

      12.0 * (s - 0.5 * (@n + 1.0) * t) /(@n * (@n * @n - 1))
    end
    alias gsa_slope slope
    alias sl slope

    # Gets squared norm of GSO-vectors
    def get_bb
      @bb&.dup
    end
    
    # Gets GSO-coefficient matrix
    def get_mu
      @mu&.dup
    end
  end
end
